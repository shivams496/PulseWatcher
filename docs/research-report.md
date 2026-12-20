# PulseWatcher engineering and research report

## Patch LSTM experiment in v2

The original LSTM returned nearly constant values across samples 60 through 126 in all 200 examples in the v2 library. We measured the range in that interval and called a trace flat if it was below 0.001 in normalized units. No Patch LSTM example met that criterion. Mean squared error on this deliberately balanced gallery fell from 0.03740 to 0.00361. These examples illustrate shape fidelity. The benchmark uses the complete test split.

Patch LSTM splits 187 samples into 17 consecutive patches of 11. A bidirectional 16-unit LSTM encodes them. A linear bottleneck with eight values feeds a 64-unit GELU decoder with separate outputs for each sample. Each run used Adam at 0.003 for 16 epochs, with the same seeds, batch size, training subset policy and calibration rule as the baseline. This is an exploratory follow-up using previously examined cohorts. The earlier models and their results are retained from v1. We checked the dataset manifests against the previous release and scored the new model against both datasets. Independent prospective validation remains outstanding.

On MIT-BIH, Patch LSTM flagged 4,108 of 5,370 positive beats and 14,421 of 42,185 reference beats. On INCART it flagged 2,030 of 2,049 positive beats and 33,622 of 38,666 reference beats. The high external false alarm rate rules out replacing the default on the strength of this reconstruction improvement. See the full results for per-symbol metrics, shifts under noise and timing.

The example gallery keeps the first and last v1 examples in each group for continuity. The other slots rotate through eligible records. Existing intermediate example numbers therefore identify different beats. Use the release, record and center sample together when reporting results.

## Assessment and release

PulseWatcher started as a Streamlit heartbeat explorer with an LSTM checkpoint, an experimental CNN, plot images, and a PDF generator. The original pipeline discarded the source identifiers before splitting. A reconstruction of the archived data matched at least 351 training and 828 final-test windows to record 221. The archived output also mixed benchmark thresholds, fallback metrics, and clinical interpretations derived from fixed sample ranges. [Source review and historical replay](audit.md).

| Function | Original project | Research release |
| --- | --- | --- |
| Dataset | Shuffled arrays without record IDs | Checksummed WFDB records, annotated subject groups and disjoint partitions |
| Model evaluation | Separate threshold policies and sampled dashboard plots | Same folds and fixed threshold policy across four models, with per-symbol results and external validation |
| Import | First numeric column or fallback sample | Explicit CSV schemas, input bounds, validated scaling and public sample provenance |
| ECG analysis | Single beat | Single beats and multi-beat recordings with supplied R peaks and linked RR timing |
| Explanation | Fixed wave ranges and disease suggestions | Observed and reconstructed traces, sample-wise residuals and reference percentile |
| Interface | Divergent Streamlit entry points | Responsive React workspace, evaluation, simulated replay and session review |
| Reports and delivery | Streamlit PDF and unpinned Docker | In-memory vector PDF, versioned model artifacts, pinned builds and automated checks |

## Protocol and provenance

PhysioNet MIT-BIH Arrhythmia Database v1.0.0 provides 48 records from 47 subjects. The study excludes four traditionally omitted paced records (102, 104, 107 and 217). The split follows the broad de Chazal inter-patient design with record 202 moved alongside record 201, and a fixed validation subset carved from the remaining development records. PhysioNet confirms that 201 and 202 share a subject. Every included source file is checked against PhysioNet's published SHA-256 list. The research release contains a small attributed bundle of normalized MIT-BIH examples. [MIT-BIH source and license](https://physionet.org/content/mitdb/1.0.0/), [De Chazal et al.](https://doi.org/10.1109/TBME.2004.827359), [release dataset manifest](../artifacts/dataset.json).

| Partition | Records | Subjects | Eligible windows | Literal N windows |
| --- | ---: | ---: | ---: | ---: |
| Training | 16 | 16 | 38,279 | 27,120 |
| Validation | 7 | 6 | 14,859 | 13,036 |
| Held-out test | 21 | 21 | 47,555 | 34,371 |
| Separate INCART subset | 17 | 8 | 40,715 | See external manifest |

All models use 187 samples at 360 Hz, centered on reference beat fiducials. The pipeline selects MLII by name, including channel 1 (zero-based) for record 114. Per-window min–max scaling uses only that window. Invalid, flat, boundary-truncated, paced, unspecified and non-beat annotations are excluded according to the checked-in mapping. Bundle branch and escape variants stay in the reference N group for evaluation, but fitting uses only literal N. A symmetric exact window fingerprint check found zero overlaps among the new partitions. A second preparation run reproduced all four archive hashes byte for byte. [Signal and annotation policy](../research/dataset.py), [WFDB annotation codes](https://physionet.org/physiotools/wag/annot-5.htm).

Each seed uses 8,192 literal N training windows sampled without replacement. Both original network architectures use Adam, learning rate 0.001, batch size 128, six CPU epochs, and MSE loss. PCA uses eight components fit to the same seed's training subset. The budget gives a controlled comparison of the original architectures and a fast statistical baseline. It differs from the archived LSTM's training schedule and label policy.

Each model and seed uses the 95th percentile of its reference validation errors. The model choice was based on mean validation average precision (AP), with a 0.01 AP margin for replacing the LSTM in the validation ranking. The selected trial seed was fixed at 17. The test sets did not drive threshold, seed or hyperparameter fitting. The explorer displays alternative thresholds on the validation cohort. [Frozen selection](../artifacts/selection.json), [study implementation](../research/study.py).

The external check used INCART records I01–I17, from the first eight documented source patients. The pipeline selects lead II and uses rational polyphase resampling from 257 to 360 Hz, with transformed annotation positions. For all models, the MIT-BIH threshold was applied unchanged to the 40,715 external beats. INCART is an exploratory external subset with different leads, recording conditions, class prevalence and patient selection. [INCART source and license](https://physionet.org/content/incartdb/1.0.0/), [external manifest](../artifacts/external.json).

## Scientific results

The old 0.921 LSTM AP and 0.7529 F1 are reproducible under the archive's mixed-record protocol. Record overlap, positive prevalence, and annotation handling make direct comparison with the new test unsuitable. The table below compares the re-fitted original architectures with PCA on identical held-out patients and labels. AP is the stepwise area under the precision–recall curve. [Archived results](audit.md), [complete new results](../artifacts/study.json).

### Held-out MIT-BIH, seed 17

| Model | AP | ROC-AUC | Precision | Sensitivity | Specificity | F1 | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 0.485 | 0.682 | 28.12% | 57.52% | 81.28% | 0.378 | 18.72% | 42.48% |
| Patch LSTM | 0.295 | 0.783 | 22.17% | 76.50% | 65.81% | 0.344 | 34.19% | 23.50% |
| CNN | 0.145 | 0.489 | 25.66% | 16.54% | 93.90% | 0.201 | 6.10% | 83.46% |
| PCA | 0.313 | 0.806 | 22.64% | 78.40% | 65.90% | 0.351 | 34.10% | 21.60% |

| Model | TN / FP / FN / TP | AP 95% subject-bootstrap interval | Held-out AP across seeds 17, 43 and 71 |
| --- | --- | --- | --- |
| LSTM | 34,289 / 7,896 / 2,281 / 3,089 | 0.231–0.733 | 0.485, 0.482, 0.497 |
| Patch LSTM | 27,764 / 14,421 / 1,262 / 4,108 | 0.102–0.655 | 0.295, 0.307, 0.347 |
| CNN | 39,613 / 2,572 / 4,482 / 888 | 0.063–0.295 | 0.145, 0.257, 0.179 |
| PCA | 27,802 / 14,383 / 1,160 / 4,210 | 0.106–0.680 | 0.313, 0.307, 0.316 |

The bootstrap resamples the 21 test subject groups with replacement for 200 draws. It describes cohort uncertainty at the fixed operating point and does not include retraining uncertainty. The large intervals limit claims of a robust advantage. Positive beats are 11.3% of this cohort.

| Annotation group | Beats | LSTM sensitivity | CNN sensitivity | PCA sensitivity |
| --- | ---: | ---: | ---: | ---: |
| S (supraventricular ectopic) | 1,782 | 1.2% | 9.7% | 58.2% |
| V (ventricular ectopic) | 3,201 | 88.5% | 22.1% | 95.9% |
| F (fusion) | 387 | 60.2% | 1.8% | 26.6% |

### External INCART, seed 17

| Model | AP | ROC-AUC | Precision | Sensitivity | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | 0.143 | 0.834 | 19.18% | 73.11% | 83.68% | 0.304 |
| CNN | 0.046 | 0.496 | 4.83% | 38.07% | 60.22% | 0.086 |
| PCA | 0.067 | 0.640 | 5.71% | 99.71% | 12.71% | 0.108 |

LSTM, CNN and PCA mean validation APs were 0.706, 0.317 and 0.841 respectively. PCA met the prespecified validation margin. Its held-out AP and external specificity did not support promoting it as a replacement. The release retains the existing LSTM architecture as the workspace default, re-fitted with clean partitions. It keeps PCA's validation selection intact in the study artifacts, exposes all models, and reports the measured generalization gap. A new promotion claim needs a fresh confirmatory cohort.

### Perturbations and CPU measurements

White noise at 2% of normalized span and a 50 Hz sinusoid at 3% of span were added in separate stress tests before renormalization. These were controlled perturbations, and real motion and electrode artifacts remain unmeasured. LSTM specificity moved from 81.3% clean to 88.3% and 86.2%. CNN specificity fell from 93.9% to 69.1% and 37.8%. PCA specificity fell from 65.9% to 57.3% and 54.4%. AP and sensitivity for every condition are in the results.

| Model | Median / p95, one beat | Median / p95, batch of 128 | Serialized artifact |
| --- | --- | --- | ---: |
| LSTM | 1.728 / 2.065 ms | 50.179 / 70.270 ms | 462.9 KiB |
| CNN | 0.176 / 0.283 ms | 3.999 / 4.456 ms | 73.7 KiB |
| PCA | 0.004 / 0.004 ms | 0.021 / 0.022 ms | 7.1 KiB |

These timings cover warmed CPU reconstruction in-process using two configured threads. Request handling and browser rendering add overhead. The Docker process used approximately 338 MiB resident memory after startup and 357 MiB after browser tests, with a 1.17 GB local image. The read-only container smoke test used a two-CPU Docker limit and a 16 GiB memory limit.

## Verification, security and operating limits

- Backend verification ran 30 pytest cases covering preprocessing, leakage, incompatible parameters, streamed upload limits, numeric validation, all released models, PDF generation, and corrupted artifacts.
- Browser verification ran four Playwright end-to-end cases, including real sample navigation, validation threshold interaction, single-beat and annotated uploads, keyboard focus restoration, and desktop and mobile axe scans. Screenshots were inspected at 1440 × 960, 820 × 1080 and 390 × 844 in light and dark themes across the workspace and evaluation views.
- Locked dependencies passed the npm and PyPI advisory checks at the time of release. The PyTorch CPU local version was looked up by its upstream version for advisory matching. The final CPU image and HTTP API were smoke-tested locally. GitHub Actions runs the suite and Docker builds on the repository.
- CSV bodies are processed in memory with actual-byte counting, supported content type, caps on sample and beat counts, and a request timeout. Request bodies and filenames are excluded from app logs. Uploaded signals are absent from server storage, and reports include the derived waveform by design. Checkout artifacts are checked against the release manifest before use, NumPy pickle is disabled, and PyTorch loads only state-dict weights.
- Reviewed CSV markers support retrospective beat segmentation and RR timing. Automatic peak detection, HRV, waveform delineation, clinical rhythm classification, device connectivity, patient-specific thresholds, public WFDB upload and multi-lead inference need additional validation. WFDB is supported in the reproducible dataset pipeline.
- Clinical use is outside the project's validation. Preserving independently validated signal provenance matters more than an apparent improvement on the benchmark. Future research should focus on a larger, representative validation cohort, a morphology or timing model for S-group beats, noise-stress data and a fresh external test set.

Source changes and verification history are recorded in the [GitHub repository](https://github.com/shivams496/PulseWatcher), [pull requests](https://github.com/shivams496/PulseWatcher/pulls?q=is%3Apr+codex%2Fpulsewatcher-research-platform), and [Actions runs](https://github.com/shivams496/PulseWatcher/actions/workflows/verify.yml). Rollout and rollback are described in the [deployment guide](deployment.md).

## Résumé bullets

- Built a patient-disjoint ECG anomaly evaluation pipeline with checksum-verified PhysioNet inputs, independent threshold calibration, and 47,555 held-out beats across 21 subjects.
- Benchmarked LSTM, CNN and PCA reconstruction across three seeds and an independent INCART subset, reporting error rates, subject-bootstrap intervals and CPU inference costs.
- Delivered a React and FastAPI research workspace with interactive ECG traces, annotated CSV analysis, in-memory PDF reports and a tested CPU Docker build.

## Technical interview questions

**How did you detect and remove evaluation leakage?** The original arrays mixed beats from a shared recording. We matched archived windows to a known source record, rebuilt the data from WFDB, split by subject before windowing, kept records 201 and 202 together, checked exact normalized-window overlap, and isolated validation calibration from final test reporting.

**Why was the PCA candidate retained without making it the default?** Its validation AP led the cohort, but its strongest test advantage was sensitivity and it flagged most external reference beats. The study preserves its original validation ranking and reports the evidence against replacement. Production keeps the existing LSTM architecture with leakage-controlled weights.

**What does the threshold mean?** It is the 95th percentile of reference validation MSE for one model and seed. It gives about a 5% validation reference flag rate by construction. Under cohort shift that rate can increase. The reference percentile ranks reconstruction errors, and it provides no disease probability.

**Why report both ROC-AUC and average precision?** ROC-AUC measures pairwise class ranking. AP summarizes the precision–recall tradeoff and depends on positive prevalence. The two metrics can rank models differently, as PCA and LSTM did here.

**How are timing and reconstruction related?** The waveform model scores normalized 187-sample beat windows. RR timing comes from intervals between supplied, reviewed R peaks on the original sample clock. The two measurements have distinct evidence and scope.

**How does the deployment contain uploads and verify weights?** The API counts bytes from the request stream, enforces schema and compute bounds, and analyzes data in memory. Trusted model files are digest-checked and loaded in weights-only mode. The CPU container packages the analysis artifacts and static frontend without downloading training data.
