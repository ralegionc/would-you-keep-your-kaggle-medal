# Log

## 2026-12-17: K1 simulation, FAIL

`src/sim_k1.py`, 40 repeats per cell, results in `results/k1_simulation.json`.

- Factor model (n 10k to 1M, smooth losses): all 27 cells pass (median SE_hat / SE_true within 0.8 to 1.2).
- Binary model (n 1k and 5k, accuracy-like): passes when teams submit once (K = 1). Fails in 9 of 12 cells where teams choose among 5 or 20 variants: the estimator UNDERESTIMATES noise, ratio 0.56 to 0.80.
- Cause: picking the best of K variants on the public score squeezes each team's public noise, so pub - priv spreads less than true sampling noise. The effect is strongest when variants make independent row-level errors, small n, small p.
- Direction: SE too small means fewer ties, so luck share would be UNDERSTATED. Conservative for H1, but K1 is void as pre-registered, so no hypotheses are tested yet.

## 2026-12-17: K1 rerun after Deviation 1, PASS

Estimator now uses each team's earliest (unselected) submission. Results in `results/k1_rerun_deviation1.json`, 40 repeats per cell.

- All 51 cells pass. Median SE_hat / SE_true is 0.895 to 1.102 (lowest: factor n 10k, p 0.5, K 1).
- Stress cells where the earliest submission is weaker: 0.99 to 1.10. A weaker early model slightly OVERSTATES noise (up to 10%), which would inflate luck share a little; to be reported with the H1 result.

## 2026-12-17: first real run (src/analyze.py), results NOT trustworthy as registered

K3: 461 medal competitions, 18 excluded as time-based splits, 59 for public share 0 or 100; 386 analysed (16% excluded, under the 40% limit). K2 median ratio 1.04, did not fire.

Registered estimator (Deviation 1) gives: H1 median luck share 0.77 (pass), H2 fails (threshold 0.34 vs continuous 0.90, reverse direction), H3 fails (rho 0.07, p 0.19), H4 passes (rho 0.14, p 0.004). Robustness: z 1.64 gives 0.69, Featured only gives 0.80.

Diagnostic that breaks it: in the medal band, a team's earliest submission is often junk (median 54% of band teams have an earliest private score more than 5 final-noise SDs from their final score). The SE from earliest submissions is a median 2.0x the SE from final submissions (IQR 1.2x to 7.6x, with absurd outliers from broken scores). The K1 stress test assumed the early model was only slightly weaker, which real data does not respect. So the 0.77 figure and the H2 reversal are likely inflated by junk early submissions (log-loss style metrics explode on junk, which fits H2 going the wrong way).

Bracket: with the original final-submission estimator, which K1 showed UNDERSTATES noise (ratio 0.56 to 1.0), median luck share is 0.43. That is a conservative lower bound, not a registered test. True value is likely between 0.43 and 0.77.

PREREG said no further rescue after Deviation 1, so H1-H4 are reported as above with this flag; any new estimator would be exploratory.

## 2026-12-17: exploratory analytic check (src/analytic_check.py), DOES NOT confirm the bracket

Only 7 clean competitions state a test-set size (regex hits read by hand; informs2010 dropped as a time split, allen-ai dropped for filler questions). Results in results/analytic_check.csv.

- Formula SE vs data-driven SE: the final-submission SE (the one K1 says UNDERSTATES noise) still exceeds the formula upper bound in 4 of 7 (R 8x, decoding-the-human-brain 1.3x, accelerometer 1.2x, facial-expression 1.8x). Earliest-submission SE is above in 4 of 7.
- Formula luck share: mostly low (upper bounds 6% to 30%), except stumbleupon (98 to 100%, all methods agree) and decoding-the-human-brain (1 to 88%, too wide to say).
- Reading: public-vs-private disagreement is not pure sampling noise. Grouped rows (subjects, packages, sequences) shrink the effective n, which the row-count formulas miss; or the split itself is not random, so pub-priv differences include distribution shift. The data-driven method counts both as "luck". The 43% to 77% bracket therefore measures public-private disagreement, not row-sampling luck alone.
- n = 7 is too small to settle which explanation dominates.

## 2026-12-17: Round 2 (exploratory, rule set in advance in PREREG)

- K1b (src/sim_k1b.py, junk early submissions, K 2/5/20): chosen by rule = L-MAD (worst |log ratio| 0.47). NOT validated: 0.89 to 1.05 for K >= 5, but up to 1.60 at K = 2 (the only unselected submission is the junk one). E and L with SD are 2.3x off in the factor model. Median team makes about 16 submissions.
- Real data, all six estimators (src/round2.py): median share F 0.43, F-MAD 0.23, L 0.63, L-MAD 0.35, E 0.77, E-MAD 0.43. Median gold share 0 for all. SD vs MAD matters a lot: real pub-priv differences are heavy-tailed.
- Winner inside disagreement with 2nd: 0.65 (F-MAD) to 0.79 (E); L-MAD 0.68, 263 competitions, $15.5M of $20.1M USD prizes.
- Real-data validation (src/validate_flips.py): L-MAD tied calls show public/private order flips 40.3% vs 3.3% when separated; by lead in noise units: <0.5 gives 52%, 0.5-1 gives 39%, 1-2 gives 16%, 2-4 gives 2%, >4 gives 6%. Same pattern for all six estimators.
- Added: tests/test_core.py (6 pass), figures/flip_validation.png, interactive docs/index.html (verified in browser: sort, filters, tooltip, no console errors).

## 2026-12-23: pre-publication audit, corrections to Round 2

- Competitions with zero measured noise (27 for L-MAD) had been counted as "winner separated" and as 0% medal share. They cannot be measured, so they are now dropped. This supersedes the Round 2 numbers above.
- Corrected, L-MAD, 359 competitions: winner inside disagreement 73% (six estimators: 69% to 85%), $15.5M of $19.4M; median medal share 0.39 (0.27 to 0.85); flips 40.3% when tied vs 4.2% when separated; by lead 50%, 39%, 16%, 2%, 6%. Exact ties now fall in the lowest bin.
- The registered H1 to H4 results are left as first reported, zero-noise competitions included.
- Formula check miscounted: the final-submission SE exceeds the assumed formula ceiling in 5 of 7 (socialNetwork was missed), and so does the earliest-submission SE. The AUC ceiling assumes balanced classes and a correlation of 0.5 between models, so it is not a strict maximum.
- "Median team makes about 16 submissions" was the median over competitions of the average per team. The median medal team made 28 scored submissions; 18% made fewer than 5.
- sim_k1.py --original restores the estimator that failed K1; the first three cells reproduce exactly.

## 2026-12-23: Round 3, predicted medal turnover, R1 PASS

- Plan committed first (4c7f183). The first run timed out after K4 and before any real result; the sampling was then vectorised and parallelised with the model unchanged.
- K4 known answer: bias -0.009, mean absolute error 0.029. PASS.
- Chosen on even Ids: L-MAD (MAE 0.076). Held-out odd Ids, n 175: predicted 0.267, observed 0.252, slope 0.923, correlation 0.855, MAE 0.085. R1 PASS.
- All 355: fresh-sample turnover mean 0.235 (0.210 to 0.263), median 0.122; observed public turnover 0.236. By estimator: F-MAD 0.17, L-MAD 0.24, F 0.26, E-MAD 0.28, L 0.41, E 0.44.
- Winner stays first: model 0.38, but 0.48 of private winners were first on the public board. The model looks too pessimistic about winners and K4 did not test this, so it is not reported as a finding.
- Largest miss: ai-agent-security-multi-step-tool-attacks, predicted 0.01, observed 0.99. Kept in.
- The title "Half the Medals Could Flip" is not supported (average is about a quarter), so the README and page are retitled "Would You Keep Your Kaggle Medal?". The Wall of Medals now shows predicted turnover instead of the "inside the disagreement" share.

## 2026-12-23: Round 4

Plan committed first (f8baaf9).

- A1 PASS: persistence on fragility, slope -0.177 (SE 0.022), 347 competitions, rho -0.45. A2 PASS: medal advantage 0.202, 0.182, 0.125 from stable to fragile thirds; difference 0.077 (0.057 to 0.098). Exploratory check with next-competition fixed effects and prior record, 116,313 results: medal x fragility -0.108 (SE 0.015).
- B1 FAIL: held-out R squared 0.033. B2 PASS: file size coefficient -0.062 per SD (-0.108 to -0.014), 255 competitions with a listed file. The other coefficients are associations from a model that does not predict, so they are not reported as findings.
- C1 PASS by rule: top-20 noise band chosen; held-out predicted 0.387, observed 0.413, Brier 0.193 against 0.258. But on even Ids predicted 0.392, observed 0.538; pooled 0.390 against 0.477. Fresh-sample estimate 0.43, probably low.
- D1 FAIL for Home Depot: 99 usable files, 50 kept, median true SE 0.000457, inferred 0.000263, ratio 0.576 (limit 0.667). Jigsaw toxic not tested: its answers need the competition rules to be accepted. The Home Depot answers came from a public Kaggle dataset copy (omeraflalo/home-depot-solution).
- D, exploratory (src/real_files_check.py): over 200 random splits the formula gives 1.00 of the true SE with the SD and 0.84 with the MAD. Kaggle lists the public share as 20%, which is public over all rows; over scored rows it is 30%. Correcting it gives a ratio of 0.71. The registered verdict stays FAIL.
- While writing D, the script first read the gold-tier noise; it was changed to the medal-zone noise named in the plan before any prediction file had been scored.
- The first attempts to list files and fetch notebooks were rate limited by Kaggle, and were rerun one request at a time.
