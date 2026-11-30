
**To:** Head of Risk  **From:** Credit Analytics Team  **Re:** Model-based approval threshold

**Recommendation.** Score every applicant with the calibrated XGBoost model and **decline when the
probability of default is ≥ 0.25**. This threshold minimises expected cost at a loss ratio of
**3 : 1**, the ratio we measured from Lending Club's own cash flows (a default loses ~47 % of principal,
a repaid loan earns ~16 %).

**Impact** (back-test on 30,000 held-out loans):
* approves **72%** of applicants and declines **54%** of those who later defaulted;
* default rate of the approved book falls from **20.0%** to **12.9%**;
* realised net profit **$18.6M vs. $12.2M** when approving everyone
  (**+52%**), and better than the rule "decline grades E–G"
  ($13.2M).

**Why not 10 : 1?** At the brief's 10 : 1 ratio the optimal threshold is 0.09: only **21%** of applicants
would be approved and profit would fall to **$6.2M** — the lender would avoid losses by
refusing most good customers. 10 : 1 is only right if a default really costs ten times a lost customer.

**Sensitivity.** The threshold must follow the cost ratio (t\* ≈ 1/(1+R)): at 5 : 1 it is 0.16
(approve 46%); at 10 : 1 it is 0.09 (approve 21%).
In the back-test, profit peaks at R = 3 : 1. Finance should confirm the ratio after adding funding and servicing costs,
which would move it up (to roughly 4 : 1) and the threshold down (to ~0.20).

**Caveats.** (1) The model only saw loans Lending Club had already approved (*reject inference*): its estimates for
very risky applicants are untested. (2) Accuracy drops for newer loans (AUC −0.015 on 2016–18 loans) — re-train at least
yearly and monitor. (3) Approval rates differ by income group, mostly because default rates differ; the policy should be
reviewed for fair-lending compliance before use.
