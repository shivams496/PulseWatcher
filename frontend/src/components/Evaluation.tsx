import { ArrowUpRight, ChartNoAxesCombined, Fingerprint, GitCompareArrows, SlidersHorizontal } from "lucide-react";
import { useState } from "react";
import type { ModelKey, Point, Study } from "../lib/api";
import { mse, percent, whole } from "../lib/utils";

const ORDER: ModelKey[] = ["pca", "lstm", "cnn"];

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
    { label: "Sensitivity", value: percent(scores.recall), detail: `${percent(scores.fnr)} false-negative rate` },
    { label: "Specificity", value: percent(scores.specificity), detail: `${percent(scores.fpr)} false-positive rate` },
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
          <PerformanceCurve curve={curve} points={selected.curves[curve]} prevalence={prevalence} />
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
              <dt>External INCART</dt><dd>{selected.external.ap.toFixed(3)} AP<small>{whole(study.external_size)} beats</small></dd>
            </div>}
          </dl>
          <p className="note">Only literal N beats were used for fitting. S, V and F groups form the positive evaluation class.</p>
          <a className="text-link" href="https://physionet.org/content/mitdb/1.0.0/" target="_blank" rel="noreferrer">
            PhysioNet dataset <ArrowUpRight size={14} /></a>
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
  return (
    <figure className="scope performance-curve" aria-label={curve === "pr" ? "Precision recall curve" : "Receiver operating characteristic curve"}>
      <div className="axis-title">{curve === "pr" ? "Precision" : "True positive rate"}</div>
      <div className="scope-chart">
        <div className="scope-y" aria-hidden="true">{[...ticks].reverse().map((value) => <span key={value}>{value.toFixed(2)}</span>)}</div>
        <div className="scope-center">
          <div className="scope-plot">
            <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
              {ticks.map((tick) => <g key={tick}>
                <line x1={0} x2={width} y1={tick * height} y2={tick * height} className="chart-grid-major" />
                <line x1={tick * width} x2={tick * width} y1={0} y2={height} className="chart-grid-major" />
              </g>)}
              <line x1="0" x2={width} y1={curve === "roc" ? height : (1 - prevalence) * height}
                y2={curve === "roc" ? 0 : (1 - prevalence) * height} className="mean-line" />
              <polyline points={line} className="trace performance-trace" />
            </svg>
          </div>
          <div className="scope-x" aria-hidden="true">{ticks.map((value) => <span key={value}>{value.toFixed(2)}</span>)}</div>
        </div>
      </div>
      <figcaption className="scope-caption"><span>{curve === "pr" ? "Recall" : "False positive rate"}</span>
        <span>Dashed · {curve === "pr" ? "Positive prevalence" : "Random ranking"}</span></figcaption>
    </figure>
  );
}
