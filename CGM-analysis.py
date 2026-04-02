"""
CGM eQM Analysis Pipeline
==========================
Covers four analysis phases:
  1. Cohort construction     – join CGM Rx / PGHD / eQM denominator populations
  2. Representativeness      – SMD, KS tests, propensity model, Table 1
  3. GMI business rules      – gate funnel, GMI calculation, recency logic
  4. Measure impact          – threshold crossers, ΔRate, CIs, subgroup analysis

All sections generate synthetic data so the full script runs standalone.
Swap in real DataFrames at the marked "# ── REAL DATA HOOK" comments.
"""

import numpy as np
import pandas as pd
from functools import wraps
from scipy import stats
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

SEED = 42
rng = np.random.default_rng(SEED)

args = argparse.ArgumentParser(description="CGM / eQM Analysis Pipeline")
args.add_argument("--output", type=str, default="stdout", help="Optional output file for results")

def parse_args():
    return args.parse_args()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — COHORT CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════
# Goal: produce three clearly labelled populations
#   • eqm_denom   – all ~875K Veterans in the eQM denominator
#   • cgm_rx      – ~180K Veterans with a CGM prescription (subset of eqm_denom)
#   • pghd        – Veterans actively sharing CGM data (subset of cgm_rx)
# ─────────────────────────────────────────────────────────────────────────────

def io_redirect(filepath: str):
    """Decorator to redirect print output to a file if --output is specified."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if filepath != "stdout":
                import sys
                import io
                # capture the output of the function and write to file
                old_stdout = sys.stdout
                output_capture = io.StringIO()
                try:
                    sys.stdout = output_capture
                    func(*args, **kwargs)
                finally:
                    sys.stdout = old_stdout
                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(output_capture.getvalue())
            else:
                func(*args, **kwargs)
        return wrapper
    return decorator

def make_synthetic_populations(
    n_eqm: int = 875_000,
    cgm_rx_frac: float = 0.206,       # ~180K / 875K
    pghd_frac: float = 0.35,          # ~35% of CGM Rx share data (tune to actuals)
) -> pd.DataFrame:
    """
    Build a single master DataFrame representing the full eQM denominator.
    Each row is one Veteran with flags indicating cohort membership.

    # ── REAL DATA HOOK ──────────────────────────────────────────────────────
    # Replace this function by reading your actual source tables, e.g.:
    #   eqm   = pd.read_parquet("eqm_denominator.parquet")
    #   cgm   = pd.read_parquet("cgm_rx_cohort.parquet")
    #   pghd  = pd.read_parquet("pghd_sharers.parquet")
    #   df    = eqm.merge(cgm[["veteran_id","cgm_rx_flag"]], on="veteran_id", how="left")
    #           .merge(pghd[["veteran_id","pghd_flag"]], on="veteran_id", how="left")
    #           .fillna({"cgm_rx_flag": 0, "pghd_flag": 0})
    # ────────────────────────────────────────────────────────────────────────
    """
    n_cgm   = int(n_eqm * cgm_rx_frac)
    n_pghd  = int(n_cgm * pghd_frac)

    df = pd.DataFrame({"veteran_id": np.arange(1, n_eqm + 1)})

    # ── Demographics ──────────────────────────────────────────────────────────
    df["age"] = rng.integers(25, 90, size=n_eqm)
    df["sex"] = rng.choice(["M", "F"], size=n_eqm, p=[0.90, 0.10])
    df["race_ethnicity"] = rng.choice(
        ["White", "Black", "Hispanic", "Asian", "Other"],
        size=n_eqm, p=[0.68, 0.19, 0.08, 0.02, 0.03],
    )
    df["rural"] = rng.choice([0, 1], size=n_eqm, p=[0.70, 0.30])
    df["region"] = rng.choice(
        ["Northeast", "South", "Midwest", "West"], size=n_eqm
    )

    # ── Clinical ──────────────────────────────────────────────────────────────
    df["dm_type"]      = rng.choice([1, 2], size=n_eqm, p=[0.08, 0.92])
    df["a1c_baseline"] = rng.normal(8.1, 1.6, size=n_eqm).clip(4.5, 16.0)
    df["insulin_use"]  = (df["dm_type"] == 1) | (rng.random(n_eqm) < 0.35)
    df["bmi"]          = rng.normal(31, 6, size=n_eqm).clip(15, 60)
    df["years_since_dx"]= rng.exponential(8, size=n_eqm).clip(0, 40)
    df["comorbidity_count"] = rng.integers(0, 10, size=n_eqm)

    # ── CGM Rx flag ─  biased toward insulin users and higher A1c ─────────────
    cgm_prob = 0.12 + 0.15 * df["insulin_use"].astype(float) \
                    + 0.04 * (df["a1c_baseline"] > 8).astype(float)
    cgm_prob = cgm_prob.clip(0, 1)
    df["cgm_rx_flag"] = rng.random(n_eqm) < cgm_prob

    # ── PGHD sharer flag – biased toward younger, urban, higher engagement ─────
    # NOTE: this intentional bias is what Q1 is designed to detect
    pghd_prob = np.where(df["cgm_rx_flag"], 0.10, 0.0)
    pghd_prob += np.where(df["cgm_rx_flag"] & (df["age"] < 60),  0.15, 0)
    pghd_prob += np.where(df["cgm_rx_flag"] & (df["rural"] == 0), 0.08, 0)
    pghd_prob += np.where(df["cgm_rx_flag"] & df["insulin_use"],   0.05, 0)
    pghd_prob = pghd_prob.clip(0, 1)
    df["pghd_flag"] = rng.random(n_eqm) < pghd_prob

    return df


def summarise_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    """Print population counts at each cohort level."""
    cohorts = {
        "eQM denominator":  df,
        "CGM Rx cohort":    df[df["cgm_rx_flag"]],
        "PGHD sharers":     df[df["pghd_flag"]],
        "CGM Rx non-PGHD":  df[df["cgm_rx_flag"] & ~df["pghd_flag"]],
    }
    rows = []
    for label, sub in cohorts.items():
        rows.append({
            "Cohort":           label,
            "N":                f"{len(sub):,}",
            "% of eQM denom":   f"{100*len(sub)/len(df):.1f}%",
            "Mean A1c":         f"{sub['a1c_baseline'].mean():.2f}",
            "% Insulin":        f"{100*sub['insulin_use'].mean():.1f}%",
            "% Rural":          f"{100*sub['rural'].mean():.1f}%",
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — REPRESENTATIVENESS ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
# Goal: determine whether PGHD sharers are a biased sample of the CGM Rx cohort.
# Tests:
#   • Standardized Mean Difference (SMD) for each covariate
#   • Kolmogorov-Smirnov test for continuous distributions
#   • Logistic propensity model predicting PGHD sharing
# ─────────────────────────────────────────────────────────────────────────────

CONTINUOUS_VARS = ["age", "a1c_baseline", "bmi", "years_since_dx", "comorbidity_count"]
BINARY_VARS     = ["insulin_use", "rural"]
CATEGORICAL_VARS = ["dm_type", "race_ethnicity", "region"]
SMD_THRESHOLD   = 0.10   # conventional 'well-balanced' cutoff


def compute_smd(group1: pd.Series, group2: pd.Series, binary: bool = False) -> float:
    """
    Standardized Mean Difference.
    SMD ≤ 0.10 is the conventional threshold for balance.
    For binary vars uses pooled proportion; for continuous uses pooled SD.
    """
    if binary:
        p1, p2 = group1.mean(), group2.mean()
        pooled_se = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
        return abs(p1 - p2) / (pooled_se + 1e-9)
    else:
        pooled_sd = np.sqrt((group1.var() + group2.var()) / 2)
        return abs(group1.mean() - group2.mean()) / (pooled_sd + 1e-9)


def representativeness_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a Table-1-style comparison: PGHD sharers vs. CGM Rx non-sharers.
    Returns a DataFrame with SMD, KS p-value, and balance flag per variable.
    """
    cgm_df   = df[df["cgm_rx_flag"]].copy()
    pghd     = cgm_df[cgm_df["pghd_flag"]]
    non_pghd = cgm_df[~cgm_df["pghd_flag"]]

    rows = []

    for col in CONTINUOUS_VARS:
        smd = compute_smd(pghd[col], non_pghd[col])
        ks_stat, ks_p = stats.ks_2samp(pghd[col], non_pghd[col])
        rows.append({
            "Variable":     col,
            "Type":         "continuous",
            "PGHD mean":    f"{pghd[col].mean():.2f}",
            "non-PGHD mean":f"{non_pghd[col].mean():.2f}",
            "SMD":          round(smd, 3),
            "KS p-value":   f"{ks_p:.4f}",
            "Balanced":     "✓" if smd <= SMD_THRESHOLD else "✗  FLAG",
        })

    for col in BINARY_VARS:
        smd = compute_smd(pghd[col].astype(float), non_pghd[col].astype(float), binary=True)
        rows.append({
            "Variable":     col,
            "Type":         "binary",
            "PGHD mean":    f"{pghd[col].mean():.3f}",
            "non-PGHD mean":f"{non_pghd[col].mean():.3f}",
            "SMD":          round(smd, 3),
            "KS p-value":   "—",
            "Balanced":     "✓" if smd <= SMD_THRESHOLD else "✗  FLAG",
        })

    # Categorical: SMD on each level's prevalence
    for col in CATEGORICAL_VARS:
        levels = df[col].unique()
        smds = []
        for level in levels:
            g1 = (pghd[col] == level).astype(float)
            g2 = (non_pghd[col] == level).astype(float)
            smds.append(compute_smd(g1, g2, binary=True))
        mean_smd = np.mean(smds)
        rows.append({
            "Variable":     col,
            "Type":         "categorical",
            "PGHD mean":    "—",
            "non-PGHD mean":"—",
            "SMD":          round(mean_smd, 3),
            "KS p-value":   "—",
            "Balanced":     "✓" if mean_smd <= SMD_THRESHOLD else "✗  FLAG",
        })

    return pd.DataFrame(rows)


def propensity_model(df: pd.DataFrame) -> dict:
    """
    Logistic regression predicting PGHD sharing within the CGM Rx cohort.
    Returns AUROC and coefficient table; high AUROC = systematic selection bias.

    Interpretation guide:
      AUROC ~0.50 → PGHD sharing is essentially random within CGM Rx → low bias
      AUROC ~0.70+ → strong systematic selection → weighting/stratification needed
    """
    cgm_df = df[df["cgm_rx_flag"]].copy()

    # One-hot encode categoricals
    feature_df = pd.get_dummies(
        cgm_df[CONTINUOUS_VARS + BINARY_VARS + CATEGORICAL_VARS],
        columns=CATEGORICAL_VARS,
        drop_first=True,
    ).astype(float)

    X = feature_df.values
    y = cgm_df["pghd_flag"].astype(int).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    model.fit(X_scaled, y)

    y_pred_proba = model.predict_proba(X_scaled)[:, 1]
    auroc = roc_auc_score(y, y_pred_proba)

    coef_df = pd.DataFrame({
        "Feature":      feature_df.columns,
        "Coefficient":  model.coef_[0].round(4),
        "Odds ratio":   np.exp(model.coef_[0]).round(3),
    }).sort_values("Coefficient", ascending=False)

    # Attach propensity scores back to cgm_df for optional IPW weighting
    cgm_df = cgm_df.copy()
    cgm_df["propensity_score"] = y_pred_proba

    return {
        "auroc":    round(auroc, 4),
        "coefs":    coef_df,
        "cgm_df":   cgm_df,
    }


def compute_ipw_weights(cgm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Inverse Probability Weighting for PGHD sharers.
    Reweights the PGHD sharer sample to match the full CGM Rx distribution.
    Use these weights in downstream rate calculations to correct for selection bias.

    Formula:
        w = 1 / P(PGHD=1 | X)   for PGHD sharers
        w = 1 / P(PGHD=0 | X)   for non-sharers (if needed for comparison)
    """
    if "propensity_score" not in cgm_df.columns:
        raise ValueError("Run propensity_model() first to attach propensity scores.")

    cgm_df = cgm_df.copy()
    ps = cgm_df["propensity_score"].clip(0.01, 0.99)  # trim extreme weights
    cgm_df["ipw_weight"] = np.where(
        cgm_df["pghd_flag"],
        1.0 / ps,
        1.0 / (1.0 - ps),
    )
    # Stabilize: multiply by marginal P(PGHD)
    p_share = cgm_df["pghd_flag"].mean()
    cgm_df["ipw_weight"] = np.where(
        cgm_df["pghd_flag"],
        cgm_df["ipw_weight"] * p_share,
        cgm_df["ipw_weight"] * (1 - p_share),
    )
    return cgm_df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — GMI BUSINESS RULES & GATE FUNNEL
# ═══════════════════════════════════════════════════════════════════════════════
# Gate sequence for each PGHD sharer:
#   G1 → ≥14 days of concurrent CGM data before data-cut date
#   G2 → ≥70% sensor wear during that 14-day window
#   G3 → GMI successfully calculated  (3.31 + 0.02392 × mean_glucose)
#   G4 → GMI data-cut date is more recent than the Veteran's most recent A1c date
# ─────────────────────────────────────────────────────────────────────────────

WEAR_THRESHOLD  = 0.70    # 70% sensor wear required
MIN_WINDOW_DAYS = 14
GMI_INTERCEPT   = 3.31
GMI_SLOPE       = 0.02392
LATENCY_DAYS    = 3       # Saturday - 3 days


def get_data_cut_date(reference_date: pd.Timestamp = None) -> pd.Timestamp:
    """
    Return the most recent data-cut date = most recent Saturday - 3 days.
    Refresh day is Saturday (weekday index 5).
    """
    if reference_date is None:
        reference_date = pd.Timestamp.today().normalize()
    # Roll back to the most recent Saturday
    days_since_sat = (reference_date.weekday() - 5) % 7
    last_saturday  = reference_date - pd.Timedelta(days=days_since_sat)
    return last_saturday - pd.Timedelta(days=LATENCY_DAYS)


def calculate_gmi(mean_glucose_mgdl: float) -> float:
    """GMI (%) = 3.31 + 0.02392 × mean glucose (mg/dL)"""
    return GMI_INTERCEPT + GMI_SLOPE * mean_glucose_mgdl


def make_synthetic_cgm_records(pghd_df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate CGM upload records for PGHD sharers.
    Each row is one Veteran's most recent upload window assessment.

    # ── REAL DATA HOOK ──────────────────────────────────────────────────────
    # Replace with actual CGM time-series records from OCC/DOEx, e.g.:
    #   cgm_records = pd.read_parquet("cgm_pghd_windows.parquet")
    #   # Expects columns: veteran_id, window_days_available,
    #   #   sensor_wear_pct, mean_glucose_mgdl, last_cgm_date, last_a1c_date
    # ────────────────────────────────────────────────────────────────────────
    """
    n = len(pghd_df)
    data_cut = get_data_cut_date()

    records = pghd_df[["veteran_id", "a1c_baseline"]].copy()

    # Simulated CGM window metrics
    records["window_days_available"] = rng.integers(7, 30, size=n)
    records["sensor_wear_pct"]       = rng.beta(5, 2, size=n)   # skewed toward high wear
    records["mean_glucose_mgdl"]     = rng.normal(165, 35, size=n).clip(60, 400)

    # Last CGM date = data-cut date (all recent uploaders)
    records["last_cgm_date"] = data_cut

    # Last A1c date: uniform between 0 and 400 days ago
    days_since_a1c = rng.integers(0, 400, size=n)
    records["last_a1c_date"] = pd.Timestamp.today().normalize() \
                               - pd.to_timedelta(days_since_a1c, unit="D")

    return records


def apply_gmi_gates(cgm_records: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all business rule gates in sequence and attach a GMI value.
    Returns the input DataFrame with gate flags and results appended.

    Gate columns added:
        gate1_window   – True if ≥14 days of CGM data available
        gate2_wear     – True if ≥70% sensor wear
        gmi_value      – Calculated GMI (NaN if gates not passed)
        gate4_recency  – True if GMI data-cut date is more recent than last A1c
        gmi_eligible   – True if all gates pass (this is the 'impact population')
    """
    df = cgm_records.copy()
    data_cut = get_data_cut_date()

    # Gate 1: minimum 14-day window
    df["gate1_window"] = df["window_days_available"] >= MIN_WINDOW_DAYS

    # Gate 2: sensor wear threshold
    df["gate2_wear"] = df["sensor_wear_pct"] >= WEAR_THRESHOLD

    # GMI calculation (only where both gates pass)
    gates_12 = df["gate1_window"] & df["gate2_wear"]
    df["gmi_value"] = np.where(
        gates_12,
        df["mean_glucose_mgdl"].apply(calculate_gmi),
        np.nan,
    )

    # Gate 4: recency — GMI data-cut vs last A1c date
    df["gate4_recency"] = gates_12 & (pd.Timestamp(data_cut) > df["last_a1c_date"])

    # All gates combined
    df["gmi_eligible"] = df["gate4_recency"]   # gate1, 2 already embedded above

    return df


def gate_funnel_report(cgm_records: pd.DataFrame, gated: pd.DataFrame) -> pd.DataFrame:
    """Attrition table showing survivors at each gate."""
    n_total = len(gated)
    rows = [
        {"Gate": "PGHD sharers (all)",         "N": n_total,
         "Cumulative %": "100.0%", "Lost at gate": "—"},
        {"Gate": "G1: ≥14-day window",          "N": gated["gate1_window"].sum(),
         "Cumulative %": f"{100*gated['gate1_window'].mean():.1f}%",
         "Lost at gate": n_total - gated["gate1_window"].sum()},
        {"Gate": "G2: ≥70% sensor wear",        "N": (gated["gate1_window"] & gated["gate2_wear"]).sum(),
         "Cumulative %": f"{100*(gated['gate1_window'] & gated['gate2_wear']).mean():.1f}%",
         "Lost at gate": gated["gate1_window"].sum() - (gated["gate1_window"] & gated["gate2_wear"]).sum()},
        {"Gate": "G4: GMI more recent than A1c","N": gated["gmi_eligible"].sum(),
         "Cumulative %": f"{100*gated['gmi_eligible'].mean():.1f}%",
         "Lost at gate": (gated["gate1_window"] & gated["gate2_wear"]).sum() - gated["gmi_eligible"].sum()},
    ]
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MEASURE IMPACT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
# Key calculation:
#   For each GMI-eligible Veteran, compare:
#     • A1c classification  (above/below threshold)
#     • GMI classification  (above/below threshold)
#   A "threshold crosser" is any Veteran where classification differs.
#   ΔRate = # crossers / eQM denominator N  → the actual needle movement.
# ─────────────────────────────────────────────────────────────────────────────

DMG13_THRESHOLD = 8.0   # dmg13h_ec: HbA1c < 8  → numerator (good control)
DMG23_THRESHOLD = 9.0   # dmg23h_ec: HbA1c ≥ 9  → numerator (poor control)


def classify_measure(value: pd.Series, measure: str) -> pd.Series:
    """
    Return a boolean Series indicating whether a Veteran is in the measure numerator.
      dmg13h_ec: value < 8.0  (higher rate = better)
      dmg23h_ec: value ≥ 9.0  (lower rate = better)
    """
    if measure == "dmg13h":
        return value < DMG13_THRESHOLD
    elif measure == "dmg23h":
        return value >= DMG23_THRESHOLD
    else:
        raise ValueError(f"Unknown measure: {measure}")


def measure_impact_analysis(
    gated: pd.DataFrame,
    n_eqm_denominator: int,
    weights: pd.Series = None,
) -> dict:
    """
    Compute the impact of GMI substitution on both eQM measures.

    Parameters
    ----------
    gated               : output of apply_gmi_gates(), GMI-eligible rows only
    n_eqm_denominator   : total denominator size for rate calculation (~875K)
    weights             : optional IPW weights Series aligned with gated index

    Returns
    -------
    dict with per-measure results including crosser counts, ΔRate, and 95% CI
    """
    eligible = gated[gated["gmi_eligible"]].copy()
    if weights is not None:
        eligible["weight"] = weights.loc[eligible.index]
    else:
        eligible["weight"] = 1.0

    results = {}
    for measure in ["dmg13h", "dmg23h"]:
        # Classify using A1c and using GMI
        a1c_class = classify_measure(eligible["a1c_baseline"], measure)
        gmi_class = classify_measure(eligible["gmi_value"],   measure)

        # Threshold crossers: GMI changes the classification
        crossers        = a1c_class != gmi_class
        improved        = (~a1c_class) & gmi_class    # A1c bad → GMI good
        worsened        = a1c_class & (~gmi_class)    # A1c good → GMI bad

        n_eligible      = len(eligible)
        n_crossers      = crossers.sum()
        n_improved      = improved.sum()
        n_worsened      = worsened.sum()

        # Weighted crosser count (accounts for IPW if supplied)
        w_crossers      = (eligible["weight"] * crossers).sum()

        # ΔRate = weighted crossers / eQM denominator
        # Direction: for dmg13h "improved" increases the rate (good)
        #            for dmg23h "improved" decreases the rate (good)
        direction       = 1 if measure == "dmg13h" else -1
        delta_rate      = direction * (n_improved - n_worsened) / n_eqm_denominator

        # 95% Wilson CI on the proportion of crossers (raw count, unweighted)
        # Then convert to rate-space for reporting
        ci_lo, ci_hi = proportion_confint(n_crossers, n_eligible)
        delta_ci_lo  = direction * ci_lo * n_eligible / n_eqm_denominator
        delta_ci_hi  = direction * ci_hi * n_eligible / n_eqm_denominator

        results[measure] = {
            "n_eligible":        n_eligible,
            "n_crossers":        n_crossers,
            "n_improved":        n_improved,
            "n_worsened":        n_worsened,
            "pct_crossers":      f"{100*n_crossers/n_eligible:.1f}%",
            "delta_rate_pp":     f"{100*delta_rate:+.3f} pp",
            "delta_95ci":        f"({100*delta_ci_lo:+.3f}, {100*delta_ci_hi:+.3f}) pp",
        }

    return results


def proportion_confint(count: int, nobs: int, alpha: float = 0.05) -> tuple:
    """Wilson score 95% CI for a proportion."""
    if nobs == 0:
        return (0.0, 1.0)
    z = stats.norm.ppf(1 - alpha / 2)
    p = count / nobs
    denom = 1 + z**2 / nobs
    centre = (p + z**2 / (2 * nobs)) / denom
    margin = z * np.sqrt(p * (1 - p) / nobs + z**2 / (4 * nobs**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def subgroup_impact(
    gated: pd.DataFrame,
    df_master: pd.DataFrame,
    n_eqm_denominator: int,
    groupby_col: str,
    measure: str = "dmg13h",
) -> pd.DataFrame:
    """
    Run measure_impact_analysis stratified by a groupby column.
    Useful for surfacing equity gaps (e.g. by A1c tier, DM type, rural status).

    Example groupby_col values: 'a1c_tier', 'dm_type', 'rural'
    """
    eligible = gated[gated["gmi_eligible"]].copy()

    # Attach groupby column from master if not already present
    if groupby_col not in eligible.columns:
        eligible = eligible.merge(
            df_master[["veteran_id", groupby_col]], on="veteran_id", how="left"
        )

    rows = []
    for group_val, grp in eligible.groupby(groupby_col):
        a1c_class = classify_measure(grp["a1c_baseline"], measure)
        gmi_class = classify_measure(grp["gmi_value"],   measure)
        crossers  = (a1c_class != gmi_class).sum()
        improved  = ((~a1c_class) & gmi_class).sum()
        worsened  = (a1c_class & (~gmi_class)).sum()
        direction = 1 if measure == "dmg13h" else -1
        delta     = direction * (improved - worsened) / n_eqm_denominator
        rows.append({
            groupby_col:        group_val,
            "N eligible":       len(grp),
            "Crossers":         crossers,
            "Improved":         improved,
            "Worsened":         worsened,
            "ΔRate (pp)":       f"{100*delta:+.4f}",
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — WIRE ALL PHASES TOGETHER
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    output_path = args.output if args.output else "stdout"
    @io_redirect(output_path)
    def wrap_main():
        SEP = "\n" + "─" * 70 + "\n"

        print("╔══════════════════════════════════════════════════════════════════╗")
        print("║        CGM / eQM Analysis Pipeline  –  Synthetic Run            ║")
        print("╚══════════════════════════════════════════════════════════════════╝")

        # ── Phase 1: Cohort construction ─────────────────────────────────────────
        print(SEP + "PHASE 1 — COHORT CONSTRUCTION")
        print("Building synthetic population (this is fast with real data)...")
        df = make_synthetic_populations(n_eqm=100_000)   # use 100K for speed; set to 875K in prod

        cohort_summary = summarise_cohorts(df)
        print("\nPopulation counts:\n")
        print(cohort_summary.to_string(index=False))

        n_eqm = len(df)
        pghd_df = df[df["pghd_flag"]].reset_index(drop=True)

        # ── Phase 2: Representativeness ──────────────────────────────────────────
        print(SEP + "PHASE 2 — REPRESENTATIVENESS ANALYSIS")

        rep_table = representativeness_table(df)
        print("\nSMD / balance table (PGHD sharers vs. CGM Rx non-sharers):\n")
        print(rep_table.to_string(index=False))

        flagged = rep_table[rep_table["Balanced"].str.startswith("✗")]
        if len(flagged):
            print(f"\n⚠  {len(flagged)} variable(s) with SMD > {SMD_THRESHOLD} — weighting recommended:")
            print("   " + ", ".join(flagged["Variable"].tolist()))
        else:
            print("\n✓  All variables balanced — PGHD sharers are representative.")

        print("\nFitting propensity model for PGHD sharing...")
        prop_result = propensity_model(df)
        print(f"\n  Propensity model AUROC: {prop_result['auroc']}")
        if prop_result["auroc"] > 0.65:
            print("  ⚠  AUROC > 0.65 suggests meaningful selection bias → use IPW weights")
        else:
            print("  ✓  AUROC near 0.50 → selection appears largely random")

        print("\nTop 5 predictors of PGHD sharing (by coefficient magnitude):\n")
        top5 = prop_result["coefs"].reindex(
            prop_result["coefs"]["Coefficient"].abs().nlargest(5).index
        )
        print(top5.to_string(index=False))

        # Attach IPW weights
        cgm_df_weighted = compute_ipw_weights(prop_result["cgm_df"])
        pghd_weighted   = cgm_df_weighted[cgm_df_weighted["pghd_flag"]]

        # ── Phase 3: GMI gate funnel ──────────────────────────────────────────────
        print(SEP + "PHASE 3 — GMI BUSINESS RULES & GATE FUNNEL")

        data_cut = get_data_cut_date()
        print(f"\n  Data-cut date (Saturday – 3 days): {data_cut.date()}")

        cgm_records = make_synthetic_cgm_records(pghd_df)
        gated       = apply_gmi_gates(cgm_records)

        funnel = gate_funnel_report(cgm_records, gated)
        print("\nGate attrition:\n")
        print(funnel.to_string(index=False))

        print(f"\n  GMI-eligible Veterans (all gates pass): {gated['gmi_eligible'].sum():,}")
        print(f"  As % of PGHD sharers: {100*gated['gmi_eligible'].mean():.1f}%")
        print(f"  Mean GMI (eligible):  {gated.loc[gated['gmi_eligible'], 'gmi_value'].mean():.2f}%")

        # ── Phase 4: Measure impact ───────────────────────────────────────────────
        print(SEP + "PHASE 4 — MEASURE IMPACT ANALYSIS")

        impact = measure_impact_analysis(gated, n_eqm_denominator=n_eqm)

        for measure, res in impact.items():
            label = "dmg13h_ec (A1c < 8, higher=better)" if measure == "dmg13h" \
                    else "dmg23h_ec (A1c ≥ 9, lower=better)"
            print(f"\n  {label}")
            for k, v in res.items():
                print(f"    {k:<22}: {v}")

        # ── Subgroup analysis ─────────────────────────────────────────────────────
        print("\n  Subgroup impact by A1c tier (dmg13h_ec):\n")

        # Create A1c tier column on master df
        df["a1c_tier"] = pd.cut(
            df["a1c_baseline"],
            bins=[0, 7, 8, 9, 99],
            labels=["<7", "7–8", "8–9", "≥9"],
        )
        gated_with_ids = gated.merge(df[["veteran_id", "a1c_tier"]], on="veteran_id", how="left")

        subgroup = subgroup_impact(
            gated_with_ids, df,
            n_eqm_denominator=n_eqm,
            groupby_col="a1c_tier",
            measure="dmg13h",
        )
        print(subgroup.to_string(index=False))

        print("\n  Subgroup impact by DM type (dmg13h_ec):\n")
        gated_with_ids2 = gated.merge(df[["veteran_id", "dm_type"]], on="veteran_id", how="left")
        subgroup2 = subgroup_impact(
            gated_with_ids2, df,
            n_eqm_denominator=n_eqm,
            groupby_col="dm_type",
            measure="dmg13h",
        )
        print(subgroup2.to_string(index=False))

        print(SEP)
        print("Pipeline complete. Swap synthetic data for real sources at '# ── REAL DATA HOOK' comments.")

    wrap_main()


if __name__ == "__main__":
    main()