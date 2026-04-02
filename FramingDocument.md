This is a rich, well-scoped analytical problem. Let me walk through both questions systematically with a clear implementation framework — covering the cohort sampling strategy, the GMI business rule pipeline, and how to estimate measure impact. I'll use visuals to anchor the architecture.

---

## Overall framing

You're essentially solving two linked problems: (1) a **sampling validity problem** — do your PGHD sharers look like the broader CGM Rx population? — and (2) a **measurement substitution impact problem** — if you swap in GMI where it's more recent than A1c, how much does that actually change the measure denominators and performance scores?

Let me start with the data ecosystem and how these pieces connect:---

## Question 1: Cohort representativeness

The goal here is to determine whether your PGHD sharers are a biased sample of the CGM Rx population — and if not, what matching or weighting strategy you'd need before extrapolating findings to the broader 180K cohort. Here's how I'd structure the analysis:**Key implementation notes for Q1:**

The most important thing to check is whether PGHD sharing itself is a *health-behavior-correlated* activity — highly engaged Veterans with better-controlled diabetes may be disproportionately more likely to share data. This would create a selection bias that inflates apparent GMI benefit in the sample. Your propensity model for PGHD sharing should include the clinical vars (especially baseline A1c tier) and CGM engagement vars to surface this. A logistic regression predicting `PGHD_sharer = 1/0` with those features, and then examining AUROC and calibration, is the right diagnostic.

For the "few key characteristics" pull from the CGM Rx cohort to match against — I'd prioritize **baseline A1c band** (< 8 / 8–9 / ≥ 9, since these map directly to the two measures), **diabetes type**, **insulin use**, and **VAMC rurality** as your primary stratification variables. Those four will tell you whether your PGHD sample is enriched with already-well-controlled T2 suburban Veterans — which would be the most problematic bias for this analysis.

---

## Question 2: How often does GMI actually displace A1c, and does it move the needle?

This requires working through the business rules cascade carefully. Here's the logic:**The crux of Q2 is a 5-part funnel.** You need to count how many Veterans simultaneously satisfy all of these conditions to find the "active impact" population:

1. In the eQM denominator
2. PGHD sharer with calculable GMI (passes the 14-day window and ≥70% wear gates)
3. GMI data-cut date is more recent than their most recent A1c on file
4. Their GMI classification **differs** from their A1c classification at the measure threshold (the < 8% or ≥ 9% cutoff)

Only condition 4 actually moves a measure numerator or denominator. Veterans where both GMI and A1c fall on the same side of the threshold are a "wash."

---

## Implementation roadmap

Here's how I'd sequence the actual work across the two questions:---

## A few critical analytical nuances to flag

**On the recency rule specifically:** The GMI data-cut date is always Saturday - 3 days, so it's a fixed, rolling date. But A1c testing frequency in VA is highly variable — some Veterans get tested every 3 months, others may have an A1c from 11+ months ago. This means the recency rule will disproportionately favor GMI substitution for Veterans with older A1c records, who are likely patients with lower care engagement. This could actually *hurt* the dmg23h_ec (poor control) measure rate if these are also higher-A1c patients — a counterintuitive finding worth testing directly.

**On "moving the needle":** The relevant math is `ΔRate = (# threshold crossers who pass all gates) / 875,000`. Even if 30,000 PGHD sharers qualify for GMI substitution, and 20% of those cross a threshold, that's 6,000 / 875,000 = ~0.7% rate change. Whether that's meaningful depends on what the current baseline rate is and whether the VA considers that a reportable change. I'd frame the output as a range estimate with confidence intervals rather than a point estimate, given the sample extrapolation involved.

**On the DOEx/OCC handoff:** Since OCC prepares the GMI and hands it to eQM via DOEx, and eQM then handles the recency logic and threshold evaluation — your analysis ideally needs to be coordinated with the eQM team so you can run the full gate logic on the eQM denominator file directly, not just on the PGHD subset. Phase 3 really needs that joint data access to avoid double-extrapolation.