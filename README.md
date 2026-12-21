---
title: PulseWatcher
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# PulseWatcher

PulseWatcher is an ECG morphology research workspace. It compares an observed beat with a model reconstruction, shows the samples with the largest residuals, and lets researchers review results against thresholds established on a separate validation cohort. The release is designed for education and research.

**Research paused on 21 December 2026.** The [live Cobalt app](https://shivams496-pulsewatcher.hf.space/) runs four single-beat reconstruction models with LSTM as the default. The newer classifier uses marked beats from a full recording and remains offline. [Resume the experiment](#research-checkpoint) · [View the frozen results](https://github.com/shivams496/PulseWatcher/blob/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c/docs/rhythm-study.md)

[![Verify PulseWatcher](https://github.com/shivams496/PulseWatcher/actions/workflows/verify.yml/badge.svg)](https://github.com/shivams496/PulseWatcher/actions/workflows/verify.yml)

![PulseWatcher workstation showing a real MIT-BIH ECG beat](docs/screenshots/workspace-desktop.png)

[Compare models](docs/screenshots/compare.png) · [Evaluation](docs/screenshots/evaluation-dark.png) · [Explainability](docs/screenshots/workstation-explainability.png) · [Simulation](docs/screenshots/workstation-simulation.png) · [Tablet](docs/screenshots/workspace-tablet.png) · [Mobile](docs/screenshots/workspace-mobile.png) · [Example PDF](docs/screenshots/research-report.pdf) · [Before and after](docs/workstation.md)

## Workspace

PulseWatcher opens in Cobalt with a midnight background. The observed ECG is blue and the reconstruction is dashed amber. The theme button switches to a light version and saves the preference on this device.

- Rotate the illustrative 3D heart, pause the animation or go directly to **Analysis**. The heartbeat animation is illustrative and has no role in scoring.
- Browse 200 held-out MIT-BIH examples. **Compare** aligns two models on the same input, with a shared scale and linked sample cursor. The original LSTM, experimental Patch LSTM, CNN and PCA are available.
- Inspect aligned observed and reconstructed waveforms with a crosshair, zoom, pan, and a linked residual heatmap. Playback offers playback speed, pause, resume and reset, then reveals the saved full-beat assessment.
- Upload an isolated beat or an annotated recording as CSV. Reviewed R peaks support multi-beat navigation and RR timing. Search this tab’s session history and reopen past analyses or reports. Uploads and PDF generation run in memory.
- View ROC and precision–recall curves, the confusion matrix, annotation-level results, and the reference error distribution with a validation-only threshold explorer. Export an individual beat assessment as a vector PDF.

## Architecture

```mermaid
flowchart LR
    A[Versioned PhysioNet records] --> B[Subject-disjoint preparation]
    B --> C[Fit and calibrate]
    C --> D[Held-out and external evaluation]
    D --> E[Versioned artifacts and metrics]
    F[React and TypeScript workspace] <--> G[FastAPI]
    G --> H[CPU reconstruction engine]
    E --> H
    G --> I[In-memory PDF renderer]
```

The UI uses React, TypeScript, Tailwind CSS, and shadcn-style components backed by Radix primitives. FastAPI serves the built frontend and JSON endpoints from one origin. The model engine uses a fixed 187-sample interface for all four models. Releasing verified weights and metrics separately from runtime code keeps training dependencies out of the CPU image.

## Data and results

MIT-BIH data came from PhysioNet version 1.0.0. The versioned manifest records source checksums, records, annotation counts, and exclusions. The partitions contain **16 training, 6 validation, and 21 test subjects**. Records 201 and 202 belong to the same person and stay in validation. The pipeline pairs MLII with expert fiducial annotations, extracts 187 samples centered on each accepted beat, and normalizes each beat independently. Literal N beats are the only examples used for fitting. The evaluation groups S, V, and F form the positive class.

| Model, seed 17 | Avg. precision | ROC-AUC | Precision | Sensitivity | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM autoencoder | **0.485** | 0.682 | **28.1%** | 57.5% | 81.3% | **0.378** |
| Patch LSTM (experimental) | 0.295 | 0.783 | 22.2% | 76.5% | 65.8% | 0.344 |
| 1D CNN autoencoder | 0.145 | 0.489 | 25.7% | 16.5% | **93.9%** | 0.201 |
| PCA reconstruction | 0.313 | **0.806** | 22.6% | **78.4%** | 65.9% | 0.351 |

These results cover 47,555 MIT-BIH beats, of which 5,370 are positive. Thresholds come from the 95th percentile of validation reference errors and were frozen before testing. The original LSTM stays the workspace default. Its reconstruction can flatten the central peak. Patch LSTM preserves more of that shape but flagged 87.0% of reference beats in the external INCART subset, compared with 16.3% for the original LSTM. Both are research tools. PCA led validation but had lower held-out average precision and substantially lower specificity on the external INCART subset. The result files include seed-by-seed variation, subject-bootstrap intervals, noise stress tests and CPU latency. [Full research report](docs/research-report.md), [study results](artifacts/study.json), [original audit](docs/audit.md).

Dataset terms and documentation are available from [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), [St. Petersburg INCART Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/), and [WFDB annotation definitions](https://physionet.org/physiotools/wag/annot-5.htm). PhysioNet lists both datasets under the Open Data Commons Attribution License v1.0. The bundled samples are normalized excerpts of MIT-BIH and retain the source record and annotation. The reference-protocol lineage follows [de Chazal, O'Dwyer and Reilly](https://doi.org/10.1109/TBME.2004.827359), with the paired-subject correction and an explicit validation partition.

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js 22.12 or newer. The image and CI use Linux x86-64 and Node 24.

```bash
uv sync --locked --no-dev
npm ci --prefix frontend
npm run build --prefix frontend
uv run --no-sync python app.py
```

Open http://localhost:7860. Set `PORT` to use another port. For frontend development, keep the API on 7860 and run `npm run dev --prefix frontend`.

### CSV inputs

- **Isolated beat**. Supply one numeric column with 10–4,096 samples and optional `ecg` header. Use a pre-centered beat. The normalized sample axis has no physical timing.
- **Annotated recording**. Supply UTF-8 `ecg,peak` CSV with reviewed R peaks marked `1` and other rows marked `0`. Provide the actual sample rate between 100 and 1,000 Hz. The application extracts and analyzes valid centered windows and derives RR intervals from the supplied markers. Use at most 60,000 samples and 200 marked beats.
- The upload limit is 2 MiB. Use de-identified research data. Switching or comparing models and generating reports for CSV inputs resends the file to the same server. Use the waveform and RR data in a PDF only when the report's intended audience can access that recording.

### Docker and Hugging Face Spaces

```bash
docker build -t pulsewatcher .
docker run --rm --cpus=2 --memory=16g -p 7860:7860 pulsewatcher
```

The Docker SDK metadata and port 7860 match Hugging Face Spaces requirements. See the [CPU deployment and rollback procedure](docs/deployment.md) for staging and smoke checks. The [live Space](https://huggingface.co/spaces/shivams496/Pulsewatcher) runs the Docker release.

## Reproduce the study

```bash
uv sync --locked --group research
uv run --no-sync python -m research.dataset --raw research-data/mitdb --output research-data/prepared
uv run --no-sync python -m research.dataset --external --raw research-data/incart --output research-data/prepared
uv run --no-sync python -m research.study fit --data research-data/prepared --runs research-data/runs --models lstm
uv run --no-sync python -m research.study fit --data research-data/prepared --runs research-data/runs --models cnn pca patch
uv run --no-sync python -m research.study finalize --data research-data/prepared --runs research-data/runs --external --output research-data/reproduced
```

The fitting commands read training and validation files. Finalization writes the selection and threshold policy before opening either holdout. Compare metrics and split hashes rather than model archive byte streams or wall-clock timings across different CPU and library versions.

### Verification

```bash
uv run --no-sync pytest -q
PORT=3000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python app.py
```

In a second terminal, use the built frontend and running API.

```bash
npx --prefix frontend playwright install chromium
npm test --prefix frontend
```

The suite covers split checks, alignment, parsing, model outputs, checksum rejection, upload size boundaries, PDF generation, keyboard interactions, and end-to-end accessibility checks. The GitHub workflow also builds and smoke-tests the CPU container.

## Research scope

AP depends on positive prevalence and the cohorts differ in population and acquisition. The small validation cohort and wide subject-bootstrap intervals limit generalization. Reconstruction error describes waveform mismatch and the percentile ranks that error against validation reference beats. Timing reflects reviewed CSV markers. PulseWatcher is a research and educational prototype without clinical validation. The [research report](docs/research-report.md) explains the evidence and remaining work for rhythm, quality, and multi-lead models.

## Research checkpoint

**21 December 2026** · [Research branch](https://github.com/shivams496/PulseWatcher/tree/research/beat-context) · [Frozen code and results](https://github.com/shivams496/PulseWatcher/tree/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c) · [Counts by recording and block](https://github.com/shivams496/PulseWatcher/blob/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c/docs/limit-counts.csv)

The experiment compares two **offline classifiers** across 950,461 labeled beats in 129 recordings. These results do not describe the live app. The later version combines two classifiers and limits additional flags to one per 100 eligible beats in each recording or half-hour block.

| Pooled measure | Previous offline classifier | Classifier with flag limit |
| --- | ---: | ---: |
| Missed positives | 10,349 | 7,750 |
| False alarms | 35,399 | 26,343 |
| Recall | 90.1% | 92.6% |
| Precision | 72.7% | 78.6% |

The limit was added after examining the long-recording results. False alarms increased on 34 recordings and misses increased on nine. On the MIT-BIH test split the later version caught only 221 of 1,782 supraventricular beats. These are retrospective results and the method needs independent evaluation before deployment.

### Where to resume

1. Start from [commit ff818ab](https://github.com/shivams496/PulseWatcher/commit/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c) on `research/beat-context`. Follow the [reproduction commands](https://github.com/shivams496/PulseWatcher/blob/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c/docs/rhythm-study.md#data-and-reproduction) in that checkout. The code refits the experimental models from public data. The repository preserves the scripts, [selected weights and cutoff](https://github.com/shivams496/PulseWatcher/blob/ff818abda8aa2a8994683c5f2f807b6b8c4d3c0c/docs/blend-selection.json), dependencies and evaluation counts. It does not include fitted classifier binaries or raw recordings.
2. Compare the regenerated `research-data/limit-counts.csv` with `docs/limit-counts.csv`. The checkpoint passed 51 Python tests. Investigate missed beats on MIT-BIH 232 and excess false alarms on LTDB 14149.
3. Reserve new recordings before further tuning. Freeze the next model and compare both missed beats and false alarms per recording on unseen data before changing the live app.
