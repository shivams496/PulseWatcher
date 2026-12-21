# Recovering missed beats under a false-alarm limit

The experimental classifier reduced both errors in each of five pooled comparisons. Individual recordings did not consistently improve. Across 129 evaluation recordings, 34 had more false alarms and nine had more missed positives. The live service is unchanged.

The comparison uses the [previous offline classifier](beat-context.md), not the live single-beat LSTM. All methods use marked beat locations, including later beats in the same block. This measures retrospective classification of marked beats, with no claim about automated peak detection or clinical use.

## Results

The arrows compare the prior classifier with the final exploratory version. Validation recordings are excluded. The long recordings account for about 70% of evaluated beats, so the total gives them considerable weight.

| Evaluation set | Recordings | Beats | Missed positives | False alarms | S beats flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| MIT-BIH test | 21 | 47,555 | 1,977 → 1,855 | 779 → 513 | 148 → 221 of 1,782 |
| INCART I01–I17 | 17 | 40,715 | 280 → 57 | 1,064 → 807 | 71 → 123 of 134 |
| INCART I18–I75 | 58 | 135,141 | 707 → 466 | 3,939 → 1,918 | 1,585 → 1,679 of 1,825 |
| SVDB test | 26 | 58,503 | 3,390 → 2,379 | 2,782 → 719 | 1,180 → 2,172 of 4,309 |
| LTDB | 7 | 668,547 | 3,995 → 2,993 | 26,835 → 22,386 | 773 → 1,117 of 1,500 |
| Total | 129 | 950,461 | 10,349 → 7,750 | 35,399 → 26,343 | |

The final method recovered 3,690 previously missed positives and missed 1,091 the prior model caught. It removed 16,614 previous false alarms while introducing 7,558 new ones. The [grouped results](limit-results.json) and [record and block counts](limit-counts.csv) include the two validation sets separately. Matrix rows are actual reference and positive beats. Columns are unflagged and flagged. Group counts are flagged and total. The positive target pools S, V and F under the [existing policy](../research/dataset.py).

### Failures that still matter

- MIT-BIH supraventricular recall reached only 12.4%. Record 232 alone had 1,369 missed positives, compared with 1,378 before. Timing that looks typical within a recording can still belong to the positive class.
- LTDB record 14149 went from 18,724 false alarms to 34,390 with the unrestricted blend and 20,134 with the limit. Record 15814 went from 1,048 misses to 1,244 with the limit.
- The limit can suppress valid flags when many positive beats occur together. It relies on the previous model for its budget. The budget controls total flags, with no guaranteed upper bound on false alarms relative to the baseline.

## How the experiment changed

1. The [initial study](../research/rhythm_study.py) compared longer-range timing and neighboring waveform features trained on the MIT-BIH training split alone or with 40 SVDB recordings. Each model used the stricter threshold required to keep false alarms at most half the previous count on each validation set. Mean validation recall selected the MIT-only variant. Both variants increased misses on MIT-BIH and the larger INCART set. [All results](rhythm-results.json) and [per-record counts](rhythm-counts.csv).
2. After seeing those outcomes, the [exploratory blend](../research/rhythm_blend.py) searched 66 combinations in steps of 10%. The cutoff allowed at most 80% of previous validation false alarms on each validation cohort. Highest mean validation recall selected 80% timing-only training data and 20% expanded training data. Both models use shape and timing. A fresh refit reproduced [the blend results](blend-results.json) and [counts](blend-counts.csv) exactly. The [selection](blend-selection.json) was frozen before the LTDB test.
3. On all seven [long recordings](long-term-results.json), the frozen blend reduced misses from 3,995 to 2,225 but increased false alarms from 26,835 to 36,964. This was the new test of that blend.
4. After seeing the LTDB regression, the [follow-up rule](../research/alert_limit.py) retained above-threshold beats in descending score order, limited to the prior number of flags plus one per 100 eligible beats, rounded down per recording or 30-minute block. This allowance is a modeling choice. All final comparisons are retrospective. Independent evaluation of the limited version on unseen recordings is still needed. Do not promote it based on these totals.

## Data and reproduction

The original splits use [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) and [INCART](https://physionet.org/content/incartdb/1.0.0/). The [Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) uses the published record order, with 40 training, 12 validation and 26 test recordings. The [Long-Term ECG Database](https://physionet.org/content/ltdb/1.0.0/) uses all seven records. Both use the first channel and 128 Hz source timing. LTDB analysis divides records into consecutive nonoverlapping half-hour blocks and includes the last partial block. Window and block checks excluded 188 otherwise eligible centers. Exact normalized window matches against development data were checked. Record separation does not establish unique patient identities across databases.

Source credit includes Greenwald SD, *Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information* (1990), and [PhysioNet](https://physionet.org/). See each database page for attribution and terms.

Run from the repository root with the pinned CPU dependencies. The scripts check the downloaded data, fit models locally and write derived files under research-data. Use the JSON matrices and CSV counts for comparison. The additional INCART directory named fresh retains the original study naming and has already been evaluated.

```bash
uv sync --locked --group research
uv run --no-sync python -m research.dataset --raw research-data/mitdb --output research-data/prepared
uv run --no-sync python -m research.dataset --external --raw research-data/incartdb --output research-data/prepared
uv run --no-sync python -m research.context_study
uv run --no-sync python -m research.svdb
uv run --no-sync python -m research.rhythm_study
uv run --no-sync python -m research.rhythm_blend
uv run --no-sync python -m research.long_term
uv run --no-sync python -m research.alert_limit
uv run --no-sync pytest -q
```
