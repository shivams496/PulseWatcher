# PulseWatcher workstation redesign

The overview pairs the selected ECG with a [CC0 heart model by Mint](https://mint.gg/free-3d-models/anatomical-human-heart). Drag the heart or focus it and use the arrow keys and plus/minus keys. Pause motion or enable reduced motion at the operating system level. A local poster is available when WebGL fails. The stylized contraction in playback follows the playhead. It does not measure a subject’s heart motion.

**Compare** sends the same input through a second model and verifies the version, beat positions and input values before displaying the pair. Drag either trace to inspect the same sample on both. Each model has a separate validation threshold. CSV files are processed again on the same server when comparing, switching models or exporting reports. The export covers the primary model only.

[Original Streamlit interface](screenshots/legacy-streamlit.png) · [Previous React interface](screenshots/workstation-before.png) · [Current desktop overview](screenshots/workspace-desktop.png) · [Explainability](screenshots/workstation-explainability.png) · [Simulation](screenshots/workstation-simulation.png) · [Evaluation](screenshots/evaluation-dark.png) · [Mobile](screenshots/workspace-mobile.png) · [PDF](screenshots/research-report.pdf)

The two historical screenshots display the outputs of their respective models and selected samples. They illustrate the interfaces. The controlled replay below compares identical inputs.

## Repository and behavior audit

| Area | Audit finding and implementation |
| --- | --- |
| Layout and workflow | The previous release had three destinations and a pale default palette. The main trace now anchors Overview and ECG analysis, with dedicated destinations for model comparison, playback, explainability, model evaluation, session history, and reports. |
| ECG inspection | The previous trace supported a single zoom level without panning. The workspace supports two magnifications, drag and button panning, a crosshair, sample readouts and linked residual inspection. Isolated CSVs use a sample index where physical timing is unavailable. |
| Explanation and simulation | The original Streamlit dashboard used fixed wave bands and interim scores. The residual heatmap now encodes the released pointwise error, and the replay reveals the existing full-beat assessment on completion. |
| Inference | FastAPI routes, upload constraints, normalized signal preparation, checkpoint loading and strict threshold comparison use the research release's existing implementation. The study route adds a histogram of the released reference errors. |
| Data and evaluation | Checksummed MIT-BIH data, subject-disjoint folds, INCART evaluation, training artifacts and reported metrics use the existing study release. The threshold explorer displays validation results and labels the exploratory threshold separately. |
| Session and reports | Previous history was a list of summary rows. Session memory now keeps a bounded set of analysis results and uploads for inspection and report export. Reports use the existing server-side vector PDF generator. |

## Why the original and research scores differ

The historical Streamlit Space at `e85685a` used the LSTM artifact with SHA-256 `c31ece90e573406d0062b875f192ab680ae2909231792bcd8c983978d190eb30` and a threshold of **0.004332535900** from its archived 82nd-percentile workflow. The research release `dac7e08` uses a re-fitted LSTM artifact with SHA-256 `8f8f7c69b884fcdc9a41a7693bcb9e2bd825e0c3ba8bc4b0b9f4ab567afae269` and a threshold of **0.039317198098**, the 95th percentile of the subject-disjoint reference validation errors. The original preset arrays omit recording and fiducial identifiers. The current example API returns both, and its CSV route explicitly validates source format, scales windows, and rejects invalid inputs. [Historical audit](audit.md), [re-fitted benchmark and protocol](research-report.md), [frozen selection](../artifacts/selection.json).

To isolate the checkpoint difference, both LSTM checkpoints were loaded weights-only, put in evaluation mode, and run on the same already normalized float32 inputs using one CPU thread. Per-beat MSE was computed over all 187 samples. These illustrative results use the published preset endpoints. The six replayed samples had the same classification at each checkpoint's own locked threshold.

| Input from the research example API, zero-based index | Archived LSTM MSE | Released LSTM MSE | Result at both respective thresholds |
| --- | ---: | ---: | --- |
| Reference example 0 | 0.000856364146 | 0.024288717657 | Within threshold |
| Reference example 19 | 0.000590405543 | 0.021635865793 | Within threshold |
| Reference example 99 | 0.000979228877 | 0.023417370394 | Within threshold |
| Other example 0 | 0.000879647443 | 0.020404724404 | Within threshold |
| Other example 19 | 0.001386671327 | 0.023085143417 | Within threshold |
| Other example 99 | 0.013786650263 | 0.053417332470 | Above threshold |

The workstation pass retained the verified research release. A separate before-and-after check against `dac7e08` found exact equality for 20 JSON inference results, including observations, reconstructions, residuals, source metadata, percentiles, thresholds, timing and flags. The cases covered three models, both example groups, indices 0, 19 and 99, and two uploaded CSV formats. All nine release artifacts matched their existing manifest digests. The only new study response field is `reference_distribution`. Its three 32-bin histograms account for all 13,046 reference validation beats per model. [Release integrity manifest](../artifacts/integrity.json), [inference and histogram regression tests](../tests/test_api.py).

A scientific parity check can be reproduced by running the parent release on port 3001 and the current checkout on port 3000. The repository README documents the build and launch commands.

```python
from itertools import product
from urllib.request import urlopen
import json

def get(port, path):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        return json.load(response)

for model, group, index in product(
    ("lstm", "cnn", "pca"), ("reference", "other"), (0, 19, 99)
):
    path = f"/api/examples/{group}/{index}?model={model}"
    assert get(3001, path) == get(3000, path), path

study = get(3000, "/api/study")
study.pop("reference_distribution")
assert get(3001, "/api/study") == study
```

## Verification and research scope

- Baseline at `dac7e08` passed 30 pytest cases and four Playwright cases. The workstation passed 31 pytest cases and seven Playwright cases, including cursor and residual synchronization, zoom and pan, playback, history, reports, both upload formats, keyboard focus, and accessibility scans in both themes. All seven views fit tested widths of 320, 390, 820, 1,024 and 1,440 px without document overflow.
- Session history stores up to 60 results with a total of 800 beat windows and 12 MiB of uploaded input in the browser tab. Reloading the tab clears the state. The server processes uploads and generates PDFs in memory.
- The released artifacts supply beat centers where available. Validated P-wave, QRS complex, and T-wave boundaries are unavailable in this release. The heatmap describes sample-level residuals and the contribution of the highest-error samples.
- Playback uses an already analyzed beat. It shows the locked assessment at the end of replay. A percentile describes position in the reference error distribution. PulseWatcher is intended for research and education.

## Midnight research studio refinement

The dark workstation uses midnight navy and cobalt signal accents, rose
reconstructions, and red flagged assessments. The overview presents actual
selected-beat statistics and a separate rotatable, textured anatomical
illustration. The illustration is educational, not patient-specific, and
never derives motion or condition from ECG or model outputs. Its CC0 GLB and
poster are hosted with the app; WebGL-unavailable devices show a static
fallback. Asset credit is included in the UI and public asset notice.

Dataset symbols are expanded using the
[WFDB annotation code definitions](https://physionet.org/physiotools/wpg/wpg_36.htm).
Assessment copy states the model threshold comparison without implying a
clinical interpretation. Upload remains available with an outline button,
decision basis text wraps, and the viewport permits browser zoom.

The existing inference API, thresholds, research artifacts and strict CSP
remain unchanged. The 3D renderer is lazy-loaded and uses same-origin asset
bytes, no external CDN and no WASM compilation.
