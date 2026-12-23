# Half the Medals Could Flip

Kaggle scores every final submission twice, on two separate parts of the test set: a public part shown during the competition and a private part that decides the medals. This project asks how much of the medal table sits inside the disagreement between those two parts.

![The Wall of Medals](figures/wall_of_medals.png)

## Findings

Across 359 medal competitions from 2010 to 2026 where the noise could be measured:

- **In 73% of competitions, the winner's lead over second place is inside the public-to-private disagreement.** Across all six estimators the figure is 69% to 85%. Those competitions carried $15.5M of the $19.4M in prize money.
- **The median competition has 39% of its medal places inside the disagreement.** This number depends heavily on the estimator, which gives anything from 27% to 85%, so treat it as rough. The project title is a headline for that range, not a measured 50%.
- **The "tied" calls match what the two leaderboards did.** When the winner's lead is under half a noise unit, first and second were in the other order on the public board 50% of the time, which is a coin toss. Above 2 noise units this drops to 2% to 6%.

![Flip validation](figures/flip_validation.png)

"Disagreement" is not the same as pure luck. It mixes three things: random sampling of test rows, grouped rows (many rows from one subject or device), and real differences between the two parts when the split is not random. A formula check on the 7 competitions whose descriptions give a test-set size found that the final-submission noise estimate was above the assumed row-sampling ceiling in 5 of 7.

Interactive version: [ralegionc.github.io/half-the-medals-could-flip](https://ralegionc.github.io/half-the-medals-could-flip/). You can hover any competition, filter by type, and sort by share.

## Method

For two teams, the public gap minus the private gap carries no signal, only disagreement between the two parts. The spread of that quantity across pairs of teams near the medal zone, multiplied by sqrt(p) (p is the public share), gives the noise on a private gap. The test-set size is not needed. A medal team counts as inside the disagreement when its private lead over the first non-medal team is less than 1.96 times that noise.

The hard part is choosing which submission to measure the disagreement on:

| Estimator | Submission used | Problem |
|---|---|---|
| F | Final | Chosen by public score, which shrinks the spread; understates by up to 45% (K1) |
| E | Earliest | Early submissions are often junk, which inflates the spread about 2x |
| **L-MAD** (chosen) | Latest submission the team did not select, robust spread | Accurate within 0.89 to 1.05 when teams make 5 or more submissions; overstates up to 1.6x with only 2 |

The median medal-winning team made 28 scored submissions, where L-MAD performs well in simulation. About 18% made fewer than 5, where it may overstate the noise.

## Pre-registration record

[PREREG.md](PREREG.md) was written before any results and amended only through dated deviations. The repository was first committed after the work was done, so the git history does not independently prove that order. [LOG.md](LOG.md) has the full history.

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

## Reproduce

Needs the Kaggle CLI, Python 3.12, `pip install -r requirements.txt`, and about 4 GB of disk. Meta Kaggle is updated daily, so a fresh download will shift the numbers slightly.

```
kaggle datasets download kaggle/meta-kaggle -f Competitions.csv -p data/raw --unzip
kaggle datasets download kaggle/meta-kaggle -f Teams.csv -p data/raw --unzip
kaggle datasets download kaggle/meta-kaggle -f Submissions.csv -p data/raw --unzip
python src/build_tables.py
python src/earliest.py
python src/latest_unselected.py
python src/sim_k1.py 40 --original   # the K1 run that failed
python src/sim_k1.py 40              # the rerun after Deviation 1
python src/sim_k1b.py 40
python src/analyze.py
python src/analytic_check.py
python src/round2.py
python src/validate_flips.py
python src/figures.py
python -m pytest tests
```

## Limits

- Meta Kaggle does not record test-set sizes, so the formula check covers only 7 competitions.
- Time-based splits are found by a keyword search of competition descriptions, which can miss some.
- The flip check compares final submissions, which teams chose partly by public score. It shows that the noise scale is informative, not that any one medal was decided by chance.
- In 27 of 386 competitions the chosen estimator measures zero noise. They are left out of the findings above.
- Ties are counted against the first non-medal team, and for the winner against second place, not between every pair.
