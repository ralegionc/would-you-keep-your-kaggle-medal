# Would You Keep Your Kaggle Medal?

Kaggle scores every final submission twice, on two separate parts of the test set: a public part shown during the competition and a private part that decides the medals. If the private part were scored again on fresh data, how many medal places would change hands?

**About a quarter, on average. But it is very uneven: in 45% of competitions fewer than one in ten would change, and in 19% at least half would.**

![The Wall of Medals](figures/wall_of_medals.png)

Explore every competition: [interactive page](https://ralegionc.github.io/would-you-keep-your-kaggle-medal/).

## Findings

355 medal competitions, 2010 to 2026:

- **24% of medal places are predicted to change hands on fresh data** (95% interval 21% to 26%). The median competition is lower, at 12%, because a minority of very fragile competitions pull the average up.
- **The prediction was tested on competitions it had not seen.** On 175 held-out competitions it predicted that 26.7% of places would differ on the public board. The real figure was 25.2%.
- **A medal from a stable competition says more about you.** After a medal in the most stable third of competitions, people were 20 points likelier than near misses to win a medal next time. After one in the most fragile third, the edge was 12.5 points.
- **Winners are fragile too.** In 73% of 359 competitions, the winner's lead over second place is within the noise. Only 48% of private winners were also first on the public board.

![Skill](figures/skill.png)

![Held-out test](figures/heldout_turnover.png)

This is not the same as saying a quarter of medals are pure luck. Changes come from random sampling of test rows, from grouped rows (many rows from one subject or device), and from real differences between the two parts when the split is not random.

## Method

1. **Measure the noise.** For two teams, the public gap minus the private gap carries no signal, only disagreement between the two parts. Its spread across teams near the medal zone gives the noise on a score, without knowing the test-set size. The spread is measured on each team's latest submission that it did not select, because selected ones were picked for a lucky public score, and with a robust measure that ignores junk submissions.
2. **Estimate true quality.** The top scores are partly lucky, so each team's score is pulled back using the distribution of all teams (nonparametric maximum likelihood).
3. **Score again.** Draw new scores as quality plus noise, recount the medal zone, repeat.

The medal zone is the top M teams by private score, where M is the number of medals awarded.

**How the noise measure was chosen.** Four candidates were compared on competitions with an even Id, and the winner was judged once on those with an odd Id. The pass mark was fixed and committed beforehand: average error within 5 points and slope between 0.8 and 1.2. It passed with 1.5 points and 0.92. The rejected candidates gave 28% to 44% instead of 24%, so the choice matters.

**A second check, on winners.** When the winner's lead is under half a noise unit, first and second were in the other order on the public board 50% of the time, a coin toss. Above 2 noise units this is 2% to 6%.

![Flip validation](figures/flip_validation.png)

## Round 4: four further tests

The plan was committed before any of these results were computed.

| Question | Verdict | Result |
|---|---|---|
| A. Do fragile medals predict less? | **Passed both tests** | Finishing order predicts the next result less well in fragile competitions (347 competitions). The medal advantage falls from 20 to 12.5 points; difference 7.7, 95% interval 5.7 to 9.8 |
| B. Can fragility be seen before launch? | **Failed** as a prediction | Bigger sample submission files, a stand-in for test-set size, go with less fragility. But the full model explains only 3% of the variation on unseen competitions |
| C. Would the winner win again? | Passed, with doubts | About 43% would stay first. The held-out half fits (39% predicted, 41% seen on the public board), but the half used for tuning does not (39% against 54%), so 43% is probably too low |
| D. Does the noise match real prediction files? | **Failed** narrowly in one competition, other not tested | Home Depot: the inferred noise was 0.58 of the true value, outside the 0.67 limit |

**On A.** The gap remains when comparing only people who met in the same next competition, with their earlier record held fixed (exploratory). This is a pattern in who does well later, not proof of what caused it.

**On D.** With 50 real prediction files and the true answers, the noise formula itself was right on average over 200 random splits (ratio 1.00). The shortfall came from two things: the junk-resistant spread ran about 16% low here, and Kaggle's listed public share (20%) counts rows that were never scored (it is 30% of scored rows). Correcting the share gives 0.71. Both errors make the noise too small, so in competitions like this one fragility may be understated. The Jigsaw toxic comment answers sit behind rules that were not accepted, so that half was not run.

## Pre-registration record

[PREREG.md](PREREG.md) was written before any results and amended only through dated deviations. Rounds 1 and 2 were first committed after they were finished, so git does not prove their order. The Round 3 and Round 4 plans each have their own commit, made before that round was run. [LOG.md](LOG.md) has the full history.

| Step | Outcome |
|---|---|
| K1: simulation of the final-submission estimator | **Failed**: understated noise when teams pick among submissions |
| Deviation 1: earliest-submission estimator | K1 passed 51 of 51 cells |
| H1: median share at least 25% | Passed at 77%, but inflated by junk early submissions |
| H2: thresholded metrics more affected | **Failed**, in the reverse direction |
| H3: rising over time | **Failed** |
| H4: larger public share, more affected | Passed (rho 0.14, p 0.004) |
| Formula check, 7 competitions | Did not confirm; disagreement exceeds the row-sampling ceiling in 5 of 7 |
| Deviation 2: reframed from "luck" to "disagreement" | All later work is exploratory |
| Round 2: K1b with junk submissions, rule set in advance | Chose L-MAD; **not fully validated** (fails at 2 submissions per team) |
| Real-data flip check | Tied calls flip 40%, separated calls 4% |
| Round 3, K4: known-answer test of the re-scoring model | Passed (bias -0.9 points) |
| Round 3, R1: held-out turnover | **Passed**: predicted 26.7%, observed 25.2%, slope 0.92 |

## Reproduce

Needs the Kaggle CLI, Python 3.12, `pip install -r requirements.txt`, and about 5 GB of disk (18 GB with the real prediction files). Round 4D also needs the Home Depot answers, saved as `data/real/answers/solution.csv`. Meta Kaggle is updated daily, so a fresh download will shift the numbers slightly.

```
kaggle datasets download kaggle/meta-kaggle -f Competitions.csv -p data/raw --unzip
kaggle datasets download kaggle/meta-kaggle -f Teams.csv -p data/raw --unzip
kaggle datasets download kaggle/meta-kaggle -f Submissions.csv -p data/raw --unzip
kaggle datasets download kaggle/meta-kaggle -f TeamMemberships.csv -p data/raw --unzip
python src/build_tables.py
python src/earliest.py
python src/latest_unselected.py
python src/sim_k1.py 40 --original   # the K1 run that failed
python src/sim_k1.py 40              # the rerun after Deviation 1
python src/sim_k1b.py 40
python src/analyze.py
python src/analytic_check.py
python src/round2.py
python src/rescore.py                # Round 3, about 4 minutes on 5 cores
python src/validate_flips.py
python src/persistence.py            # Round 4A, also needs TeamMemberships.csv
python src/persistence_check.py
python src/file_sizes.py && python src/design.py                     # Round 4B
python src/winners.py                                                # Round 4C
python src/fetch_predictions.py home-depot-product-search-relevance  # Round 4D, about 13 GB
python src/real_files.py && python src/real_files_check.py
python src/figures.py
python -m pytest tests
```

## Limits

- The prediction is for averages. For a single competition it is typically off by about 9 points, and sometimes far more. The worst held-out miss was a 2026 competition predicted at 1% where 99% of places differed.
- Fresh private data cannot be observed. The held-out test is on the public board, which is the closest real substitute, and final submissions were partly chosen by public score.
- Kaggle's public share can include unscored rows. How many competitions this affects is unknown.
- Meta Kaggle does not record test-set sizes, so the formula check covers only 7 competitions.
- Time-based splits are found by a keyword search of competition descriptions, which can miss some.
- The flip check compares final submissions, which teams chose partly by public score. It shows that the noise scale is informative, not that any one medal was decided by chance.
- In 27 of 386 competitions the chosen measure finds zero noise, and 4 more have too few teams to re-score. They are left out.
- Ties are counted against the first non-medal team, and for the winner against second place, not between every pair.
