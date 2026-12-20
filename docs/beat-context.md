# Does beat timing reduce false alarms?

In this retrospective experiment a supervised classifier using beat timing and waveform shape raised fewer false alarms than the released LSTM on all three evaluation cohorts. Performance varied substantially between patients and datasets. The classifier missed **1,634 of 1,782 supraventricular beats** in the MIT-BIH test split. Keep it experimental.

This branch changes no live predictions or UI. The classifier needs consecutive marked beats from a recording, including later beats. It cannot score the single-beat gallery or operate in real time as written. The results measure classification of already located beats. They do not validate peak finding, diagnosis or clinical use.

[Per-record counts](context-counts.csv) · [Full metrics](context-results.json) · [Short-clip results](context-clips.json) · [Classifier](../research/context.py) · [Evaluation](../research/context_study.py)

## What was measured

The positive class pools S, V and F under the [existing annotation policy](../research/dataset.py). The N group is the reference class. Precision is the share of flagged beats that belong to the positive class. Recall is the share of all positives flagged. False alarm rate is the share of reference beats flagged. All percentages below pool beats within each cohort.

### MIT-BIH test

47,555 beats from 21 patients across 21 recordings.

| Method | Precision | Recall | False alarm rate | False alarms | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released LSTM | 28.1% | 57.5% | 18.7% | 7,896 | 2,281 |
| Patch LSTM | 22.2% | 76.5% | 34.2% | 14,421 | 1,262 |
| PCA | 22.6% | 78.4% | 34.1% | 14,383 | 1,160 |
| Supervised shape only | 51.2% | 69.1% | 8.4% | 3,533 | 1,657 |
| Shape and timing | 81.3% | 63.2% | 1.8% | 779 | 1,977 |
| Shape and timing, lower threshold | 64.9% | 69.8% | 4.8% | 2,028 | 1,621 |

### Previously examined INCART records I01–I17

40,715 beats from 8 patients across 17 recordings.

| Method | Precision | Recall | False alarm rate | False alarms | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released LSTM | 19.2% | 73.1% | 16.3% | 6,312 | 551 |
| Patch LSTM | 5.7% | 99.1% | 87.0% | 33,622 | 19 |
| PCA | 5.7% | 99.7% | 87.3% | 33,751 | 6 |
| Supervised shape only | 15.7% | 94.6% | 27.0% | 10,448 | 110 |
| Shape and timing | 62.4% | 86.3% | 2.8% | 1,064 | 280 |
| Shape and timing, lower threshold | 45.0% | 98.0% | 6.3% | 2,452 | 41 |

### Additional INCART records I18–I75

135,141 beats from 24 patients across 58 recordings.

| Method | Precision | Recall | False alarm rate | False alarms | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released LSTM | 57.2% | 84.4% | 11.1% | 12,710 | 3,151 |
| Patch LSTM | 17.7% | 97.7% | 79.6% | 91,488 | 461 |
| PCA | 17.7% | 97.9% | 79.6% | 91,508 | 428 |
| Supervised shape only | 37.9% | 96.0% | 27.6% | 31,742 | 803 |
| Shape and timing | 83.1% | 96.5% | 3.4% | 3,939 | 707 |
| Shape and timing, lower threshold | 68.5% | 99.2% | 8.0% | 9,198 | 158 |

On the additional patients the classifier flagged 19,429 positives and 3,939 reference beats. Dividing 19,429 by all 23,368 flags gives 83.1% precision. Dividing it by all 20,136 positives gives 96.5% recall. Approximate 95% intervals from 2,000 whole-patient bootstrap draws are 75.2–91.0% and 93.9–98.6% respectively. The intervals capture sampling variation within this cohort only.

These patients came from the same database as the earlier external benchmark, with no patient overlap. Most positives here were ventricular (18,120 of 20,136). The primary classifier flagged 17,711 of them. The original MIT-BIH test had a different mix, with only 148 of 1,782 S beats and 144 of 387 fusion beats flagged. Investigate those misses before considering deployment. Additional INCART results are now known and future tuning will require a new evaluation cohort.

## What happens on short clips?

As an exploratory check, the same classifier used separate templates and timing for consecutive 30-second clips. No beats were excluded. Windows were extracted from full recordings first, so this only tests loss of context. It does not reproduce all CSV boundaries or missing peak markers.

| Split | Clips | Precision | Recall | False alarms |
| --- | ---: | ---: | ---: | ---: |
| MIT-BIH test | 1,281 | 84.8% | 61.7% | 594 |
| INCART I01–I17 | 1,020 | 65.5% | 82.1% | 888 |
| INCART I18–I75 | 3,480 | 86.1% | 89.0% | 2,882 |

## Study design and limitations

- The [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) training partition supplies labeled beats from 16 patients. The Extra Trees classifier uses waveform features relative to each recording's median beat, plus neighboring intervals. It receives neither patient IDs nor class labels as predictors. Both the timing and shape-only variants use the full unlabeled recording to build their template.
- The released reconstruction models learned from normal examples and only see individual beats. This comparison changes both training supervision and available context. Compare the two supervised variants to see the effect of adding timing under the same validation rule.
- On six validation patients the primary rule maximized F1 subject to at least 80% recall. The lower threshold uses a 90% recall floor. It was added after reviewing the old benchmark and before reading new patient results. Both thresholds use validation scores alone and stay fixed across cohorts. The floors apply only to validation.
- The two previously examined cohorts are useful for comparison. The additional [INCART](https://physionet.org/content/incartdb/1.0.0/) patients 9–32 were held out of fitting and threshold selection. Recordings were checked against source checksums. Subject overlap and exact normalized window matches with earlier data were checked. This is a retrospective analysis of public recordings.
- The old cohort baseline metrics come from the [released study](../artifacts/study.json). We reran the saved seed 17 models on the additional records using their original cutoffs. In the JSON each matrix lists rows in actual reference, positive order and columns in unflagged, flagged order. Group pairs are [flagged, total].

## Reproduce from the repository root

Use the pinned CPU environment and a clean research-data directory. These commands download public data and refit the classifier locally. The final command uses scikit-learn to verify both confusion matrices per cohort and the primary counts by recording. It raises an error on a mismatch.

```bash
uv sync --locked --group research
uv run --no-sync python -m research.dataset --raw research-data/mitdb --output research-data/prepared
uv run --no-sync python -m research.dataset --external --raw research-data/incartdb --output research-data/prepared
uv run --no-sync python -m research.context_study
uv run --no-sync python -m research.context_clips
uv run --no-sync python -m research.verify_context
uv run --no-sync pytest -q
```

Generated files stay under research-data. Floating-point scores may vary slightly across platforms. The branch contains aggregate counts and code only for this experiment. It does not distribute new patient signals or install classifier weights in the web service.
