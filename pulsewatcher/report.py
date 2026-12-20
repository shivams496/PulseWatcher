"""Generate a one-page vector research report in memory."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#101832"
MUTED = "#434f73"
PAPER = "#f2f4fe"
RULE = "#d8dff2"
AMBER = "#98570b"
COBALT = "#2546c4"
CRIMSON = "#963144"
FONTS = Path(__file__).with_name("fonts")
for name in ("Manrope-Regular", "Manrope-Bold"):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{name}.ttf")))


def research_pdf(result: dict, index: int, study: dict) -> bytes:
    beat = result["beats"][index]
    model = study["models"][result["model"]]
    source = result["source"]
    out = BytesIO()
    c = Canvas(out, pagesize=A4, pageCompression=1)
    c.setTitle("PulseWatcher · ECG research report")
    c.setAuthor("PulseWatcher")
    c.setCreator("PulseWatcher research workspace")
    width, height = A4
    left, right = 42, width - 42

    def label(value, x, y, size=9, color=MUTED, bold=False):
        c.setFillColor(HexColor(color))
        c.setFont("Manrope-Bold" if bold else "Manrope-Regular", size)
        c.drawString(x, y, value)

    def rule(y):
        c.setStrokeColor(HexColor(RULE))
        c.line(left, y, right, y)

    def surface(y, h):
        c.setFillColor(HexColor(PAPER))
        c.roundRect(left, y, right - left, h, 5, stroke=0, fill=1)

    c.setFillColor(HexColor("#090b13"))
    c.rect(0, height - 82, width, 82, fill=1, stroke=0)
    c.setFillColor(HexColor("#1a2031"))
    c.roundRect(left, height - 67, 28, 28, 5, fill=1, stroke=0)
    c.setStrokeColor(HexColor("#879dff"))
    c.setLineWidth(1.5)
    mark = c.beginPath()
    for i, (x, y) in enumerate(((4, 13), (8, 13), (11, 19), (14, 8), (18, 16), (21, 13), (24, 13))):
        (mark.lineTo if i else mark.moveTo)(left + x, height - 67 + y)
    c.drawPath(mark)
    label("PulseWatcher", left + 38, height - 57, 14, "#f2f5ff", True)
    label(datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M UTC"), right - 111, height - 56, 9, "#b2bbd5")
    rule(height - 81)
    label("ECG research report", left, 721, 30, INK, True)
    label(f"{model['name']}   /   Release {result['version']}", left, 699, 10)
    if source["kind"] == "demo":
        source_line = f"MIT-BIH record {source['record']}  |  MLII  |  annotation {source['annotation']}"
    else:
        source_line = "User-supplied annotated CSV recording" if source["kind"] == "recording" else "User-supplied single-beat CSV"
    label(f"{source_line}   /   Beat {index + 1} of {len(result['beats'])}", left, 679, 10)

    surface(582, 75)
    label("RECONSTRUCTION MSE", left + 15, 635, 8, bold=True)
    label(f"{beat['mse']:.6f}", left + 15, 611, 17, INK, True)
    label("VALIDATION THRESHOLD", left + 179, 635, 8, bold=True)
    label(f"{result['threshold']:.6f}", left + 179, 611, 17, INK, True)
    label("BEAT ASSESSMENT", left + 355, 635, 8, bold=True)
    label("Above threshold" if beat["flagged"] else "Within threshold", left + 355, 613,
          12, CRIMSON if beat["flagged"] else COBALT, True)

    delta = beat["mse"] - result["threshold"]
    label(f"Difference {delta:+.6f}", left + 15, 594, 8)
    label(f"Reference percentile {beat['percentile']:.2f}%", left + 179, 594, 8)

    label("Signal reconstruction", left, 557, 15, INK, True)
    label("Observed", right - 131, 558, 9, COBALT, True)
    label("Reconstructed", right - 61, 558, 9, AMBER, True)
    y0, chart_height = 392, 143
    lowest = min(0.0, min(beat["reconstruction"]))
    highest = max(1.0, max(beat["reconstruction"]))
    for tick in np.linspace(lowest, highest, 5):
        y = y0 + (tick - lowest) * chart_height / (highest - lowest)
        c.setStrokeColor(HexColor(RULE))
        c.setLineWidth(.5)
        c.line(left + 29, y, right, y)
        label(f"{tick:.2f}", left, y - 3, 8)
    for key, color in (("input", COBALT), ("reconstruction", AMBER)):
        samples = beat[key]
        trace = c.beginPath()
        for i, val in enumerate(samples):
            x = left + 29 + (right - left - 29) * i / (len(samples) - 1)
            y = y0 + (val - lowest) * chart_height / (highest - lowest)
            (trace.lineTo if i else trace.moveTo)(x, y)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(1.2)
        if key == "reconstruction":
            c.setDash(3, 2)
        c.drawPath(trace)
        c.setDash()
    label("Normalized amplitude   /   187 model samples", left, 374, 8)

    label("Pointwise squared error", left, 343, 15, INK, True)
    max_error = max(beat["residual"]) or 1
    bar_width = (right - left) / len(beat["residual"])
    c.setFillColor(HexColor("#304cd4"))
    for i, value in enumerate(beat["residual"]):
        c.rect(left + i * bar_width, 264, bar_width * .88, 60 * value / max_error, stroke=0, fill=1)
    top = np.argsort(beat["residual"])[-3:][::-1]
    label("Largest errors at zero-based samples " + ", ".join(map(str, top)), left, 246, 9)
    label("The reference percentile ranks error against the reference validation cohort.", left, 228, 9)
    if result["timing"] and result["timing"]["median_bpm"] is not None:
        label(f"Median rate from supplied markers: {result['timing']['median_bpm']:.1f} bpm.",
              left, 210, 9)
    elif len(result["beats"]) > 1:
        label(f"{result['flagged_count']} of {len(result['beats'])} analyzed beats above threshold.", left, 210, 9)

    rule(191)
    label("Held-out MIT-BIH results", left, 173, 11, INK, True)
    m = model["test"]
    label(f"Average precision {m['ap']:.3f}   |   ROC-AUC {m['auc']:.3f}   |   "
          f"Sensitivity {m['recall']:.1%}   |   Specificity {m['specificity']:.1%}",
          left, 154, 9)
    label(f"{study['test_size']:,} beats from {study['patients']['test']} held-out subjects.", left, 138, 9)
    rule(108)
    label("Research and education only. Clinical diagnosis requires independent assessment.", left, 89, 9, INK, True)
    label("Reconstruction error quantifies model mismatch. Uploaded filenames are excluded.", left, 73, 9)
    label("Performance varies by cohort and signal acquisition. The threshold is fixed on validation data.", left, 58, 8)
    label("PulseWatcher   ·   ECG Morphology Research", left, 40, 8)
    label("1 / 1", right - 16, 40, 8)
    c.showPage()
    c.save()
    return out.getvalue()
