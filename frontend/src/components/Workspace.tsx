import {
  Activity, ArrowLeft, ArrowRight, ArrowUpRight, AudioWaveform, Braces,
  FlaskConical, ScanLine, SlidersHorizontal, TriangleAlert,
} from "lucide-react";
import { useState } from "react";
import type { Analysis, Group, Study } from "../lib/api";
import { mse, percent } from "../lib/utils";
import { ErrorPlot, SignalChart } from "./SignalChart";
import { Assessment, BeatPicker, traceSource } from "./BeatDetails";
import { Playback } from "./Playback";
import { HeartExplorer } from "./HeartExplorer";
import { Button } from "./ui/button";

type Mode = "overview" | "analysis" | "simulation" | "explainability";

export function Workspace({ mode, activeId, result, study, group, index, beatIndex, loading, error,
  pickExample, pickBeat, retry }: {
  mode: Mode; activeId: number | undefined; result: Analysis | null; study: Study; group: Group;
  index: number; beatIndex: number; loading: boolean; error: string;
  pickExample: (group: Group, index: number) => void; pickBeat: (index: number) => void; retry: () => void;
}) {
  return (
    <section className="view" aria-label="Signal workspace">
      <section className="panel sample-panel" aria-labelledby="source-heading">
        <span className="feature-icon"><FlaskConical size={18} /></span>
        <div className="source-text">
          <h2 id="source-heading">Sample library</h2>
          <p>MIT-BIH held-out cohort</p>
        </div>
        <div className="source-controls">
          <label className="sr-only" htmlFor="population">Reference annotation group</label>
          <select id="population" value={group} onChange={(event) => pickExample(event.target.value as Group, 0)}>
            <option value="reference">Reference group</option>
            <option value="other">Other annotated beats</option>
          </select>
          <div className="stepper">
            <Button size="icon" variant="ghost" aria-label="Previous sample" disabled={index <= 0}
              onClick={() => pickExample(group, index - 1)}><ArrowLeft size={16} /></Button>
            <select className="sample-number" aria-label="Sample number" value={index}
              onChange={(event) => pickExample(group, Number(event.target.value))}>
              {Array.from({ length: study.demo[group] }, (_item, i) => <option key={i} value={i}>
                {String(i + 1).padStart(2, "0")} / {study.demo[group]}
              </option>)}
            </select>
            <Button size="icon" variant="ghost" aria-label="Next sample" disabled={index + 1 >= study.demo[group]}
              onClick={() => pickExample(group, index + 1)}><ArrowRight size={16} /></Button>
          </div>
          {result?.source.kind !== "demo" && <Button onClick={() => pickExample(group, index)}>Load sample</Button>}
        </div>
      </section>
      {loading && <div className="workspace-grid" role="status" aria-label="Loading beat analysis">
        <div className="panel skeleton scope-skeleton" /><div className="panel skeleton summary-skeleton" />
      </div>}
      {!loading && error && <div className="panel empty-state" role="alert">
        <span className="feature-icon"><TriangleAlert size={22} /></span>
        <h2>Analysis unavailable</h2><p>{error}</p>
        <Button onClick={retry}>Retry analysis</Button>
      </div>}
      {!loading && !error && result && (mode === "simulation"
        ? <Playback key={`${activeId}/${beatIndex}`} result={result} beatIndex={beatIndex} study={study} pickBeat={pickBeat} />
        : <BeatWorkspace key={`${activeId}/${beatIndex}`} mode={mode}
          result={result} beatIndex={beatIndex} study={study} pickBeat={pickBeat} />)}
    </section>
  );
}

function BeatWorkspace({ mode, result, beatIndex, study, pickBeat }: {
  mode: Exclude<Mode, "simulation">; result: Analysis; beatIndex: number;
  study: Study; pickBeat: (index: number) => void;
}) {
  const beat = result.beats[beatIndex]!;
  const [cursor, setCursor] = useState(Math.floor(beat.input.length / 2));
  const source = result.source;
  const explainability = mode === "explainability";
  const metrics = study.models[result.model].test;
  const peaks = beat.residual.map((error, sample) => ({ error, sample }))
    .sort((a, b) => b.error - a.error || a.sample - b.sample).slice(0, explainability ? 5 : 3);
  const sum = beat.residual.reduce((total, error) => total + error, 0);
  const peakShare = sum ? peaks.reduce((total, item) => total + item.error, 0) / sum : 0;

  return (
    <div className={`workspace-grid ${mode === "overview" ? "overview-grid" : ""}`}>
      {mode === "overview" && <section className="panel research-metrics span-all" aria-label="Selected beat research metrics">
        <div><span>Reconstruction MSE</span><strong className="metric-pink">{mse(beat.mse)}</strong><small>Selected beat</small></div>
        <div><span>Locked threshold</span><strong>{mse(result.threshold)}</strong><small>Validation cohort</small></div>
        <div><span>Reference percentile</span><strong>{beat.percentile.toFixed(1)}<small>%</small></strong><small>Lower-error reference beats</small></div>
        <div><span>Held-out AUROC</span><strong>{metrics.auc.toFixed(3)}</strong><small>Model evaluation</small></div>
      </section>}
      <section className="panel scope-panel" aria-labelledby="trace-title">
        <div className="panel-header">
          <div className="panel-heading">
            <span className="feature-icon"><AudioWaveform size={20} /></span>
            <div><h2 id="trace-title">{explainability ? "Residuals on the waveform" : "Beat reconstruction"}</h2>
              <p>{traceSource(result, beat)}</p>
            </div>
          </div>
          <span className="source-tag"><span />{source.kind === "demo" ? "Dataset sample" : "Uploaded signal"}</span>
        </div>
        <BeatPicker result={result} beatIndex={beatIndex} pickBeat={pickBeat} />
        <SignalChart beat={beat} cursor={cursor} setCursor={setCursor} highlight={explainability}
          rate={source.kind === "beat" ? null : (result.timing?.model_rate ?? source.rate)} />
        {mode !== "explainability" && <div className="trace-links">
          <a href="#simulation"><AudioWaveform size={15} /> Simulate beat <ArrowUpRight size={13} /></a>
          <a href="#explainability"><ScanLine size={15} /> Explain residuals <ArrowUpRight size={13} /></a>
        </div>}
      </section>
      {mode === "overview" && <HeartExplorer />}
      {mode !== "overview" && <Assessment result={result} beatIndex={beatIndex} study={study} />}
      <section className="panel error-panel" aria-labelledby="error-heading">
        <div className="panel-heading">
          <span className="feature-icon"><Activity size={20} /></span>
          <div><h2 id="error-heading">{explainability ? "Residual heatmap" : "Reconstruction error"}</h2>
            <p>Squared difference between observed and reconstructed samples</p></div>
        </div>
        <ErrorPlot beat={beat} cursor={cursor} setCursor={setCursor} heatmap={explainability} />
      </section>
      {mode === "overview" && <Assessment result={result} beatIndex={beatIndex} study={study} />}
      {mode === "overview" ? <section className="panel high-panel overview-evaluation span-all">
        <div className="panel-heading">
          <span className="feature-icon"><FlaskConical size={18} /></span>
          <div><h2>Held-out performance</h2><p>{study.models[result.model].name} · MIT-BIH</p></div>
        </div>
        <dl className="mini-metrics">
          <div><dt>AUROC</dt><dd>{metrics.auc.toFixed(3)}</dd></div>
          <div><dt>Precision</dt><dd>{percent(metrics.precision)}</dd></div>
          <div><dt>Recall</dt><dd>{percent(metrics.recall)}</dd></div>
        </dl>
        <a href="#evaluation" className="text-link">Model evaluation <ArrowUpRight size={14} /></a>
      </section> : <section className="panel high-panel" aria-labelledby="high-heading">
        <div className="panel-heading">
          <span className="feature-icon"><SlidersHorizontal size={19} /></span>
          <div><h2 id="high-heading">Largest residuals</h2><p>Inspect a sample on both charts</p></div>
        </div>
        <div className="high-list">
          {peaks.map(({ error, sample }) => <button type="button" key={sample} onClick={() => setCursor(sample)}
            aria-pressed={cursor === sample}>
            <span>Sample {String(sample).padStart(3, "0")}</span><strong>{mse(error)}</strong><ArrowRight size={15} />
          </button>)}
        </div>
        {explainability && <p className="note">These samples account for {percent(peakShare)} of the total squared error for this beat.</p>}
      </section>}
      {explainability && <details className="panel detail-panel span-all">
        <summary>How to interpret the highlighted samples</summary>
        <p className="note">Each residual is the squared difference between the input and the reconstruction. The beat score averages these residuals. A high residual identifies model mismatch at that sample. Published inputs supply a beat center where available. P-wave, QRS complex, and T-wave boundary annotations are unavailable.</p>
      </details>}
      {result.timing && <section className="panel timing-panel" aria-labelledby="timing-title">
        <div className="panel-heading">
          <span className="feature-icon"><Braces size={19} /></span>
          <div><h2 id="timing-title">Recording timing</h2><p>Calculated from supplied R-peak markers</p></div>
        </div>
        <dl className="timing-grid">
          <div><dt>Source sample rate</dt><dd>{result.timing.input_rate} Hz</dd></div>
          <div><dt>Duration</dt><dd>{result.timing.duration_s.toFixed(2)} s</dd></div>
          <div><dt>Analyzed beats</dt><dd>{result.beats.length} / {result.timing.marked_peaks}</dd></div>
          <div><dt>Median RR</dt><dd>{result.timing.median_rr_ms === null ? "Unavailable" : `${result.timing.median_rr_ms.toFixed(1)} ms`}</dd></div>
          <div><dt>Median rate</dt><dd>{result.timing.median_bpm === null ? "Unavailable" : `${result.timing.median_bpm.toFixed(1)} bpm`}</dd></div>
        </dl>
        {source.omitted > 0 && <p className="note">{source.omitted} marked peaks had a flat or incomplete window.</p>}
        {result.timing.rr_ms.length > 0 && <details className="rr-details"><summary>RR intervals ({result.timing.rr_ms.length})</summary>
          <ol>{result.timing.rr_ms.map((value, i) => <li key={i}>{value.toFixed(1)} ms</li>)}</ol>
        </details>}
      </section>}
    </div>
  );
}
