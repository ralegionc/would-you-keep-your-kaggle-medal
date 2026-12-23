# Half the Medals Are Luck: pre-registration

Written 2026-12-17, before any score gaps or noise estimates were computed. Only data coverage was looked at (counts below).

## Question

On Kaggle, how many medal places are statistically tied with the first team that missed the medal? Which competition designs hand out the most luck?

## Data

Meta Kaggle, pulled 2026-12-17 (Competitions, Teams, Submissions). Coverage check:

- 461 competitions awarded medals (291 Featured, 145 Research, 16 Recruitment, 9 Playground).
- 75,570 medal-winning teams; 75,445 of them have a private score for their final submission.
- `LeaderboardPercentage` (share of the test set used for the public board) is known for every competition: median 30%.
- Test-set size is not in Meta Kaggle.

## Key idea: noise without the test-set size

Every leaderboard scores the same final submissions twice, on two disjoint random parts of the test set: the public part (share p) and the private part (share 1 - p). For two teams A and B, let g_pub and g_priv be their score gaps on each part. If the parts are random draws, the difference g_pub - g_priv is pure sampling noise, with variance s^2 (1/p + 1/(1-p)) / n, where s^2 is the per-row variance of the paired score difference.

The noise on the private gap alone is then:

SE(g_priv) = sd(g_pub - g_priv) * sqrt(p)

Neither n nor s appears in this formula, so the test-set size is not needed. Because the gap is paired (both teams scored on the same rows), this uses the correct, smaller noise for a gap, not two independent error bars.

## Measures

For each competition:

1. **Cut team:** the best-ranked team on the private board that won no medal.
2. **Noise:** sd(g_pub - g_priv) over all pairs within a reference band (private ranks 1 to 3x the medal count), scaled by sqrt(p). This is computed separately for gold, silver and bronze boundaries using the teams adjacent to each.
3. **Tied medal:** a medal team whose private gap to the cut team is smaller than 1.96 x SE.
4. **Luck share** for the competition: the fraction of its medal teams that are tied.

Metric direction is taken from `EvaluationAlgorithmIsMax`.

## Hypotheses

- **H1 (headline):** The median luck share across medal competitions is at least 25%.
- **H2 (metric):** Competitions with thresholded metrics (accuracy, F-score, MAP@k, kappa) have higher luck share than those with continuous metrics (RMSE, MAE, log loss, AUC). Tested with a Mann-Whitney test, one-sided, alpha 0.05.
- **H3 (crowding):** Luck share rises with competition year, with Spearman rho > 0 and p < 0.05.
- **H4 (public share):** Luck share falls as `LeaderboardPercentage` falls, because a smaller public part means a larger private part and less noise on the private board. The prediction is Spearman rho > 0 between public share and luck share.

## Checks that can fail (kill switches)

- **K1 (simulation):** Build synthetic leaderboards with known per-row noise, known p and known n, and with teams choosing submissions by public score as real teams do. The estimator must recover the true SE within 20% (median across simulations). If it fails, all hypotheses are void.
- **K2 (selection inflation):** Teams pick their final submissions using the public score, which biases g_pub. If, in real data, sd(g_pub - g_priv) in the top band is more than 2x that in a mid band (ranks 200 to 400), selection dominates the noise estimate. In that case H1 is reported only with the mid-band estimate and labelled as a deviation.
- **K3 (coverage):** Competitions with p = 0, p = 100, code-competition reruns or non-random public/private splits (time-based splits, flagged from the description) are excluded. If more than 40% of medal competitions are excluded, the headline is restricted to the rest and this is stated.

## Analysis plan

1. Run the K1 simulation first. Stop if it fails.
2. Compute luck share per competition and test H1 to H4.
3. Robustness: repeat with a 1.64 x SE tie threshold, and with Featured competitions only.
4. Spot-check: for any competition whose private labels were later released, run a real bootstrap and compare it with the estimated SE (reported descriptively, not as a test).

## Hero figure

The **Wall of Medals**: one thin column per competition, ordered by date. Each column shows the medal zone with its noise band, and the tied medals glow.

## Deviations

Any change to this plan after results are seen is logged here with a date and reason.

**Deviation 1 (2026-12-17, after K1 failed, before any real score gaps were computed).** K1 showed that choosing the best of several submissions on the public score shrinks pub - priv spread, so the estimator understated noise by 20 to 45% for accuracy-like metrics (see LOG.md). New estimator: d_i = pub_i - priv_i is taken from each team's earliest scored submission, which was not chosen by public score, instead of its final selected one. Everything else is unchanged: band, sqrt(2) and sqrt(p) scaling, and the tie rule. K1 is rerun with the same grid and the same 0.8 to 1.2 pass band, plus one stress setting where the earliest submission is weaker than the final one (as in real competitions). Hypotheses are tested only if this rerun passes; there is no further rescue.

**Deviation 2 (2026-12-17, after real results and the analytic check).** The earliest-submission estimator is inflated by junk early submissions, and a formula check on 7 competitions showed public-to-private disagreement exceeds row-sampling noise (grouped rows or non-random splits). The question is reframed from "luck" to "public-to-private disagreement": what share of medal places sit inside the disagreement between the two halves of the test set. Each competition is reported as a range, from the final-submission estimator (known from K1 to understate) to the earliest-submission estimator (inflated by junk). Everything after this point is exploratory, not a test of H1 to H4.

**Round 2 plan (2026-12-17, written before running anything below).** Goal: narrow the 43% to 77% range with one estimator validated against junk early submissions.
- Candidates: (E) earliest submission, SD; (E-MAD) earliest submission, robust SD = 1.4826 x MAD; (L) latest submission that is not the final selected one, SD; (L-MAD) same with MAD. Teams with one submission fall back to it.
- Simulation K1b: the K1 grid plus junk early submissions (variant 0 is near-chance with probability 0.5) and K in {2, 5, 20}.
- Selection rule: the candidate whose worst cell is closest to 1 (smallest max |log ratio|) is chosen; it counts as validated only if every cell lies in 0.8 to 1.2. If none passes, the README keeps the range and says so.
- Exploratory additions, not hypothesis tests: share of competitions whose winner is inside the disagreement with second place, and prize money (USD) in those competitions.

## Round 3 plan (2026-12-23, committed before any Round 3 number was computed)

**Already seen:** Rounds 1 and 2, including how often the top two swap between boards. **Not seen:** how many medal-zone teams change between boards.

**Question.** If the private board were scored again on a fresh sample of the same size, what share of the medal zone would change hands?

**Medal zone.** The top M teams by private score, where M is the number of medals awarded. Turnover is the share of those M teams that are not in the top M on another scoring.

**Model.** For each competition and noise estimate: private noise = spread(d) x sqrt(p), public noise = spread(d) x sqrt(1 - p). True team quality is estimated from private scores by nonparametric maximum likelihood, so that lucky scores are pulled back. New scores are drawn as quality plus noise and the zone is recounted.

**Test against reality.** The same model predicts turnover on the *public* board, which is observed. Competitions with an even Id choose among L, L-MAD, E and E-MAD (smallest mean absolute error). F and F-MAD are shown but cannot be chosen, because they measure noise on the same scores being predicted. Competitions with an odd Id are the held-out test.

**R1, passes only if both hold on held-out competitions:** mean predicted minus mean observed turnover is within 0.05, and the slope of observed on predicted is between 0.8 and 1.2.

**K4, known answer:** on synthetic competitions the predicted fresh turnover must be within 0.03 of the truth on average. If K4 fails, no Round 3 estimate is reported.

**If R1 fails,** the observed public-board turnover is reported as a plain fact, and the fresh-sample figure is labelled unvalidated.

**Known limits.** Final submissions were partly chosen by public score, and the public part is usually smaller than the private part. Split shift counts as noise here.
