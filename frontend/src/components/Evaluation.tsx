import { ArrowUpRight, ChartNoAxesCombined, Fingerprint, GitCompareArrows, SlidersHorizontal } from "lucide-react";
import { useState } from "react";
import type { ModelKey, Point, Study } from "../lib/api";
import { mse, percent, whole } from "../lib/utils";

const ORDER: ModelKey[] = ["patch", "lstm", "cnn", "pca"];
const ARCHITECTURE: Record<ModelKey, string> = {
  patch: "Patch LSTM reads 17 groups of 11 samples in both directions, compresses the beat into eight values and redraws all 187 points separately.",
  lstm: "Two-layer LSTM encoder and decoder, each with 64 hidden units. Repeating the same decoder input can flatten the central peak.",
  cnn: "A 1D convolutional encoder with two pooling stages and an upsampling decoder with a sigmoid output.",
  pca: "Eight principal components reconstruct the beat from a linear subspace fitted to reference training windows.",
};

export function Evaluation({ study, model }: { study: Study; model: ModelKey }) {
  const selected = study.models[model];
  const trial = selected.seeds.find((row) => row.seed === study.artifacts[model].seed)!;
  const [curve, setCurve] = useState<"roc" | "pr">("pr");
  const [explore, setExplore] = useState(study.threshold_percentile);
  const point = trial.sweep.find((row) => row.percentile === explore)!;
  const scores = selected.test;
  const prevalence = study.test_positive / study.test_size;
  const conf = selected.intervals.ap;
  const testStats = [
    { label: "Average precision", value: scores.ap.toFixed(3), detail: `95% CI ${conf[0].toFixed(3)}–${conf[1].toFixed(3)}` },
    { label: "ROC-AUC", value: scores.auc.toFixed(3), detail: "Held-out MIT-BIH" },
    { label: "Precision", value: percent(scores.precision), detail: "Positive predictive value in this cohort" },
    { label: "Recall", value: percent(scores.recall), detail: `${percent(scores.fnr)} false-negative rate` },
    { label: "Specificity", value: percent(scores.specificity), detail: `${percent(scores.fpr)} false-positive rate` },
    { label: "F1 score", value: scores.f1.toFixed(3), detail: "Harmonic mean of precision and recall" },
  ];
  const matrix = [
    { label: "Reference retained", value: scores.matrix[0][0], correct: true },
    { label: "Reference flagged", value: scores.matrix[0][1], correct: false },
    { label: "Positive missed", value: scores.matrix[1][0], correct: false },
    { label: "Positive flagged", value: scores.matrix[1][1], correct: true },
  ];

  return (
    <section className="view" aria-label="Model evaluation">
      <div className="stat-grid">
        {testStats.map(({ label, value, detail }) => <section className="panel test-stat" key={label}>
          <h2>{label}</h2><strong>{value}</strong><p>{detail}</p>
        </section>)}
      </div>
      <div className="evaluation-grid">
        <section className="panel curve-panel">
          <div className="panel-header">
            <div className="panel-heading"><span className="feature-icon"><ChartNoAxesCombined size={20} /></span>
              <div><h2>Discrimination curves</h2><p>{selected.name} · Held-out MIT-BIH</p></div>
            </div>
            <div className="segments" aria-label="Curve type">
              <button aria-pressed={curve === "pr"} onClick={() => setCurve("pr")}>PR</button>
              <button aria-pressed={curve === "roc"} onClick={() => setCurve("roc")}>ROC</button>
            </div>
          </div>
          <PerformanceCurve key={curve} curve={curve} points={selected.curves[curve]} prevalence={prevalence} />
        </section>
        <section className="panel matrix-panel">
          <div className="panel-heading"><span className="feature-icon"><Fingerprint size={21} /></span>
            <div><h2>Confusion matrix</h2><p>At the locked validation threshold</p></div>
          </div>
          <div className="matrix">
            {matrix.map((cell) => <div key={cell.label} className={cell.correct ? "matrix-correct" : "matrix-error"}>
              <span>{cell.label}</span><strong>{whole(cell.value)}</strong>
            </div>)}
          </div>
          <p className="note">{whole(study.test_size)} beats · {study.patients.test} held-out subjects · {percent(prevalence)} positive</p>
          <p className="note">A false positive flags a reference beat for review. A false negative misses a beat with a positive study label.</p>
        </section>
      </div>
      <section className="panel comparison-panel">
        <div className="panel-heading"><span className="feature-icon"><GitCompareArrows size={21} /></span>
          <div><h2>Model comparison</h2><p>Same subjects, labels and threshold policy · Release seed {trial.seed}</p></div>
        </div>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Model comparison table">
          <table><thead><tr><th>Model</th><th>Avg. precision</th><th>ROC-AUC</th><th>F1</th><th>Sensitivity</th>
            <th>Specificity</th><th>CPU median</th><th>Artifact size</th></tr></thead>
            <tbody>{ORDER.map((key) => {
              const row = study.models[key];
              return <tr key={key}><th>{row.name} {key === study.default && <span className="table-tag">Default</span>}
                {key === study.validation_candidate && key !== study.default && <span className="table-tag">Validation lead</span>}</th>
                <td>{row.test.ap.toFixed(3)}</td><td>{row.test.auc.toFixed(3)}</td><td>{row.test.f1.toFixed(3)}</td>
                <td>{percent(row.test.recall)}</td><td>{percent(row.test.specificity)}</td>
                <td>{row.performance.batch_1_median_ms?.toFixed(3)} ms</td><td>{(study.artifacts[key].bytes / 1024).toFixed(1)} KiB</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
      </section>
      <div className="evaluation-grid">
        <section className="panel exploration-panel">
          <div className="panel-heading"><span className="feature-icon"><SlidersHorizontal size={20} /></span>
            <div><h2>Validation threshold explorer</h2><p>Explore validation results for {selected.name}</p></div>
          </div>
          <label className="field threshold-field">Reference error percentile
            <select value={explore} onChange={(event) => setExplore(Number(event.target.value))}>
              {trial.sweep.map((item) => <option key={item.percentile} value={item.percentile}>
                {item.percentile}th percentile{item.percentile === study.threshold_percentile ? " · Release setting" : ""}
              </option>)}
            </select>
          </label>
          <dl className="timing-grid">
            <div><dt>MSE threshold</dt><dd>{mse(point.threshold)}</dd></div>
            <div><dt>Precision</dt><dd>{percent(point.precision)}</dd></div>
            <div><dt>Sensitivity</dt><dd>{percent(point.recall)}</dd></div>
            <div><dt>Specificity</dt><dd>{percent(point.specificity)}</dd></div>
          </dl>
        </section>
        <section className="panel evidence-panel distribution-panel">
          <div className="panel-heading"><span className="feature-icon"><ChartNoAxesCombined size={20} /></span>
            <div><h2>Reconstruction error distribution</h2><p>Reference validation beats · 32 equal-width MSE bins</p></div>
          </div>
          <Distribution histogram={study.reference_distribution[model]} locked={scores.threshold} explored={point.threshold} />
        </section>
      </div>
      <div className="evaluation-grid">
        <section className="panel evidence-panel">
          <div className="panel-heading"><span className="feature-icon"><Fingerprint size={21} /></span>
            <div><h2>Cohorts and labels</h2><p>PhysioNet research records</p></div>
          </div>
          <dl className="timing-grid">
            {(["train", "validation", "test"] as const).map((key) => <div key={key}>
              <dt>{key === "train" ? "Training cohort" : key === "validation" ? "Validation" : "Held-out test"}</dt>
              <dd>{study.patients[key]} subjects<small>{whole(study.splits[key].beats)} eligible beats</small></dd>
            </div>)}
            {selected.external && study.external_size !== null && <div>
              <dt>External INCART</dt><dd>{selected.external.ap.toFixed(3)} AP<small>{whole(study.external_size)} beats · {percent(selected.external.fpr)} false positives among reference beats</small></dd>
            </div>}
          </dl>
          <p className="note">Only literal N beats were used for fitting. S, V and F groups form the positive evaluation class.</p>
          <a className="text-link" href="https://physionet.org/content/mitdb/1.0.0/" target="_blank" rel="noreferrer">
            PhysioNet dataset <ArrowUpRight size={14} /></a>
        </section>
        <section className="panel evidence-panel">
          <div className="panel-heading"><span className="feature-icon"><GitCompareArrows size={20} /></span>
            <div><h2>Architecture and limitations</h2><p>{selected.name} · Release seed {trial.seed}</p></div>
          </div>
          <p className="note">{ARCHITECTURE[model]}</p>
          <p className="note">Each normalized window contains 187 samples. Training, threshold selection, and test results use disjoint subject cohorts. External performance can shift with population and acquisition.</p>
          <p className="note">The task is reconstruction-based morphology assessment. Validation covers labeled research datasets.</p>
          <a className="text-link" href="https://github.com/shivams496/PulseWatcher/blob/main/docs/research-report.md" target="_blank" rel="noreferrer">
            Research methodology <ArrowUpRight size={14} /></a>
        </section>
      </div>
      <details className="panel detail-panel">
        <summary>Results by beat annotation</summary>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Results by annotation table">
          <table><thead><tr><th>Annotation</th><th>Group</th><th>Test beats</th><th>Flagged</th><th>Flag rate</th></tr></thead>
            <tbody>{selected.by_symbol.map((row) => <tr key={row.symbol}><th>{row.symbol}</th><td>{row.group}</td>
              <td>{whole(row.count)}</td><td>{whole(row.flagged)}</td><td>{percent(row.rate)}</td></tr>)}</tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

function PerformanceCurve({ curve, points, prevalence }: { curve: "pr" | "roc"; points: Point[]; prevalence: number }) {
  const width = 600;
  const height = 205;
  const line = points.map(([px, py]) => `${px * width},${(1 - py) * height}`).join(" ");
  const ticks = [0, .25, .5, .75, 1];
  const [hover, setHover] = useState<number | null>(null);
  const point = hover === null ? null : points[hover];
  return (
    <figure className="scope performance-curve" aria-label={curve === "pr" ? "Precision recall curve" : "Receiver operating characteristic curve"}>
      <div className="axis-title">{curve === "pr" ? "Precision" : "True positive rate"}</div>
      <div className="scope-chart">
        <div className="scope-y" aria-hidden="true">{[...ticks].reverse().map((value) => <span key={value}>{value.toFixed(2)}</span>)}</div>
        <div className="scope-center">
          <div className="scope-plot" onPointerMove={(event) => {
            const bounds = event.currentTarget.getBoundingClientRect();
            const x = (event.clientX - bounds.left) / bounds.width;
            const y = 1 - (event.clientY - bounds.top) / bounds.height;
            let closest = Infinity;
            let index = 0;
            points.forEach(([px, py], i) => {
              const distance = (px - x) ** 2 + (py - y) ** 2;
              if (distance < closest) { closest = distance; index = i; }
            });
            setHover(index);
          }}>
            <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
              {ticks.map((tick) => <g key={tick}>
                <line x1={0} x2={width} y1={tick * height} y2={tick * height} className="chart-grid-major" />
                <line x1={tick * width} x2={tick * width} y1={0} y2={height} className="chart-grid-major" />
              </g>)}
              <line x1="0" x2={width} y1={curve === "roc" ? height : (1 - prevalence) * height}
                y2={curve === "roc" ? 0 : (1 - prevalence) * height} className="mean-line" />
              <polyline points={line} className="trace performance-trace" />
              {point && <>
                <line x1={point[0] * width} x2={point[0] * width} y1={0} y2={height} className="cursor-line" />
                <circle cx={point[0] * width} cy={(1 - point[1]) * height} r={4} className="cursor-dot" />
              </>}
            </svg>
          </div>
          <div className="scope-x" aria-hidden="true">{ticks.map((value) => <span key={value}>{value.toFixed(2)}</span>)}</div>
        </div>
      </div>
      <figcaption className="scope-caption"><span>{curve === "pr" ? "Recall" : "False positive rate"}</span>
        <span>Dashed · {curve === "pr" ? "Positive prevalence" : "Random ranking"}</span></figcaption>
      <div className="curve-inspector">
        <label>Inspect curve point <input type="range" min="0" max={Math.max(0, points.length - 1)} value={hover ?? 0}
          onChange={(event) => setHover(Number(event.target.value))} /></label>
        <output>{point ? `${point[0].toFixed(3)} / ${point[1].toFixed(3)}` : "x / y"}</output>
      </div>
    </figure>
  );
}

function Distribution({ histogram, locked, explored }: {
  histogram: Study["reference_distribution"][ModelKey]; locked: number; explored: number;
}) {
  const [selected, setSelected] = useState(0);
  const { edges, counts } = histogram;
  const maxCount = Math.max(1, ...counts);
  const start = edges[0]!;
  const extent = edges.at(-1)! - start;
  const width = 600;
  const height = 124;
  const step = width / counts.length;
  const x = (value: number) => (value - start) / extent * width;
  const light = selected * step;
  return <figure className="distribution">
    <div className="axis-title">Reference beats per bin</div>
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img"
      aria-label="Histogram of validation reconstruction errors with the release threshold"
      onPointerMove={(event) => {
        const bounds = event.currentTarget.getBoundingClientRect();
        setSelected(Math.min(counts.length - 1, Math.max(0,
          Math.floor((event.clientX - bounds.left) * counts.length / bounds.width))));
      }}>
      {[0, 1, 2, 3, 4].map((i) => <line key={i} x1={0} x2={width} y1={i * height / 4} y2={i * height / 4} className="chart-grid-major" />)}
      {counts.map((count, index) => {
        const bar = count / maxCount * (height - 6);
        return <rect key={index} x={index * step + 1} width={step - 2} y={height - bar} height={bar}
          className={index === selected ? "histogram-bar chosen-bin" : "histogram-bar"} />;
      })}
      <rect x={light} y="0" height={height} width={step} className="trace-highlight" />
      <line x1={x(locked)} x2={x(locked)} y1={0} y2={height} className="locked-threshold" />
      {explored !== locked && <line x1={x(explored)} x2={x(explored)} y1={0} y2={height} className="explored-threshold" />}
    </svg>
    <figcaption className="histogram-axis"><span>{start.toPrecision(2)}</span><span>Reconstruction MSE</span><span>{edges.at(-1)!.toPrecision(2)}</span></figcaption>
    <div className="histogram-legend"><span><i /> Release threshold {mse(locked)}</span>
      {explored !== locked && <span><i className="explorer-key" /> Explorer {mse(explored)}</span>}</div>
    <div className="curve-inspector">
      <label>Inspect bin <input type="range" min="0" max={counts.length - 1} value={selected}
        onChange={(event) => setSelected(Number(event.target.value))} /></label>
      <output>{mse(edges[selected]!)}–{mse(edges[selected + 1]!)} · {whole(counts[selected]!)} beats</output>
    </div>
  </figure>;
}
