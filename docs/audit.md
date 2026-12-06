# Original PulseWatcher audit

Reviewed GitHub main at `3544bbddceaeb52f56dd27a22f2049208cd0b224` and the Hugging Face Space manifest at `e85685afd89edeedfddead73d17087e0e47be1ce`. Reviewed both Python entry points, every training and evaluation script, the LFS payloads, dependency and deployment files, documentation, and figures. The Space used the Streamlit SDK on CPU Basic at the time of inspection.

| Priority | Finding | Impact |
| --- | --- | --- |
| Critical | `src/preprocess.py` shuffled normal windows across records, then discarded record IDs. `src/split_holdout.py` split these pre-shuffled pools again. | The reported holdout did not establish patient independence. Record 221 alone contributed at least 351 exact float32-matched training windows and 828 final test windows. |
| Critical | Preprocessing used the first channel without checking lead identity and treated every annotation other than `N` as anomalous. | Record 114 put V5 first. Rhythm boundaries, signal artifacts, and other non-beat markers could enter positive examples. Fixed visualization regions were interpreted as disease evidence without delineation or clinical validation. |
| High | The LSTM threshold used a validation-normal F1 sweep. The CNN used a training percentile. The dashboard also computed a ROC curve and matrix on differently sampled pools. | The published comparison mixed protocols and denominators. Fallback scores, training loss, and the root app's hard-coded metrics did not track the loaded model. |
| High | Old training used unseeded shuffles, accepted object deserialization on NumPy arrays, and loaded PyTorch checkpoints without an explicit weights-only restriction or digest. | Runs and inputs could not be reliably reproduced or authenticated. Missing LFS payloads produced opaque startup errors. |
| High | The upload parser selected the first numeric column, dropped missing rows, inferred units from range and silently switched back to a preset beat after parse failure. | Time columns, invalid rows and malformed or oversized recordings could produce confusing results. Fixed-window preprocessing could warp continuous recordings. |
| High | PDF and Streamlit views made disease suggestions based on arbitrary sample ranges. Simulated partial-beat errors used the full-beat reference distribution. | The output could be mistaken for clinical guidance or real-time scoring. |
| Medium | Benchmark and evaluation scripts ran large single transfers or batches. The dashboard rendered a separate trace for each point segment and synchronously animated playback. | Unnecessary CPU/RAM load on the free tier and slow reruns. |
| Medium | Requirements were unpinned. Docker repeated the dependency list and omitted ReportLab. The Git ignore file was UTF-16 and bytecode was tracked. | Fresh builds were inconsistent and immaterial generated files appeared in source control. |
| Medium | There were two divergent Streamlit entry points, no automated test suite and stale documentation and figures. | Behavior depended on how the app was launched. Old metrics could outlive their artifacts. |
| Optional | There was no validated multi-lead model, ECG delineator, device input, or longitudinal patient corpus. | Those capabilities need additional data and protocols before they can be assessed. |

## Verified historical replay

The committed LFS payloads passed `git lfs fsck`. All seven data arrays were numeric with 187 columns and loaded with pickle disabled. The four checked train/test or validation/test array pairings had no bit-identical float32 rows. Matching against PhysioNet windows still identified shared recording membership, a distinct source of leakage.

Replaying archived weights against the archived 7,478 reference and 16,654 positive test rows reproduced the saved metrics within floating-point precision. This was a historical replay using the archived labels and thresholds. The new scientific benchmark re-fits the original architectures and compares every candidate on identical data under the new protocol.

| Archived model | Precision | Recall | F1 | ROC-AUC | Average precision | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| LSTM | .8842 | .6556 | .7529 | .8505 | .9209 | 6048 / 1430 / 5736 / 10918 |
| CNN | .7160 | .2676 | .3896 | .6622 | .7720 | 5710 / 1768 / 12197 / 4457 |

The older preprocessing did not keep source checksums, record IDs, or annotation metadata. Matching record 221 establishes a lower bound on overlap. It cannot recover exact lineage for the other archived beats.

Sources [original GitHub revision](https://github.com/shivams496/PulseWatcher/tree/3544bbddceaeb52f56dd27a22f2049208cd0b224), [live Space at audit](https://huggingface.co/spaces/shivams496/Pulsewatcher/tree/e85685afd89edeedfddead73d17087e0e47be1ce), [PhysioNet MIT-BIH 1.0.0](https://physionet.org/content/mitdb/1.0.0/).
