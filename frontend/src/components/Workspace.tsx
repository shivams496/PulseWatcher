import {
  Activity, ArrowLeft, ArrowRight, AudioWaveform, BadgeCheck, Braces, CircleDot,
  FlaskConical, Pause, Play, SlidersHorizontal, TriangleAlert,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { Analysis, Group, ModelResult, Study } from "../lib/api";
import { mse, whole } from "../lib/utils";
import { ErrorPlot, SignalChart } from "./SignalChart";
import { Button } from "./ui/button";

export function Workspace({ result, study, group, index, beatIndex, loading, error,
  pickExample, pickBeat, retry }: {
  result: Analysis | null; study: Study; group: Group; index: number; beatIndex: number;
  loading: boolean; error: string; pickExample: (group: Group, index: number) => void;
  pickBeat: (index: number) => void; retry: () => void;
}) {
  return (
    <section className="view" aria-label="Signal workspace">
      <section className="panel sample-panel" aria-labelledby="source-heading">
        <span className="feature-icon"><FlaskConical size={20} /></span>
        <div className="source-text">
          <h2 id="source-heading">Sample library</h2>
          <p>MIT-BIH held-out examples</p>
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
            <span aria-live="polite">{index + 1} / {study.demo[group]}</span>
            <Button size="icon" variant="ghost" aria-label="Next sample" disabled={index + 1 >= study.demo[group]}
              onClick={() => pickExample(group, index + 1)}><ArrowRight size={16} /></Button>
          </div>
          {result?.source.kind !== "demo" && <Button onClick={() => pickExample(group, index)}>Load sample</Button>}
        </div>
      </section>
      {loading && <div className="workspace-grid" aria-busy="true" aria-label="Loading beat analysis">
        <div className="panel skeleton scope-skeleton" /><div className="panel skeleton summary-skeleton" />
      </div>}
      {!loading && error && <div className="panel empty-state" role="alert">
        <span className="feature-icon"><TriangleAlert size={22} /></span>
        <h2>Analysis unavailable</h2><p>{error}</p>
        <Button onClick={retry}>Retry sample</Button>
      </div>}
      {!loading && !error && result && <BeatWorkspace key={`${result.model}/${result.source.kind}/${result.source.example}/${beatIndex}`}
        result={result} beatIndex={beatIndex} study={study} pickBeat={pickBeat} />}
    </section>
  );
}

function BeatWorkspace({ result, beatIndex, study, pickBeat }: {
  result: Analysis; beatIndex: number; study: Study; pickBeat: (index: number) => void;
}) {
  const beat = result.beats[beatIndex]!;
  const [cursor, setCursor] = useState(93);
  const [reveal, setReveal] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const count = beat.input.length;
  const source = result.source;
  const model = study.models[result.model];

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let startTime = 0;
    function animate(now: number) {
      if (!startTime) startTime = now;
      const position = Math.min(count - 1, Math.floor((now - startTime) * speed / 12));
      setReveal(position);
      setCursor(position);
      if (position < count - 1) frame = requestAnimationFrame(animate);
      else { setPlaying(false); setReveal(null); }
    }
    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [playing, speed, count]);

  function togglePlayback() {
    if (playing) { setPlaying(false); setReveal(null); }
    else { setReveal(0); setPlaying(true); }
  }

  const top = beat.residual.map((error, i) => ({ error, i }))
    .sort((a, b) => b.error - a.error || a.i - b.i).slice(0, 3);

  return (
    <div className="workspace-grid">
      <section className="panel scope-panel" aria-labelledby="trace-title">
        <div className="panel-header">
          <div className="panel-heading">
            <span className="feature-icon"><AudioWaveform size={21} /></span>
            <div><h2 id="trace-title">Beat reconstruction</h2>
              <p>{source.kind === "demo" ? `MIT-BIH ${source.record} · MLII · Annotation ${source.annotation}`
                : source.kind === "recording" ? `Annotated CSV · Source sample ${whole(beat.position)}` : `Single-beat CSV · ${whole(source.samples)} input samples`}</p>
            </div>
          </div>
          <span className="source-tag"><span />{source.kind === "demo" ? "Dataset sample" : "Uploaded signal"}</span>
        </div>
        {result.beats.length > 1 && <div className="batch-controls">
          <label htmlFor="beat-select">Recording beat</label>
          <select id="beat-select" value={beatIndex} onChange={(event) => pickBeat(Number(event.target.value))}>
            {result.beats.map((item, i) => <option key={item.position} value={i}>Beat {i + 1}{item.flagged ? " · Above threshold" : ""}</option>)}
          </select>
          <span>{result.flagged_count} of {result.beats.length} above threshold</span>
        </div>}
        <SignalChart beat={beat} cursor={cursor} setCursor={setCursor} reveal={reveal}
          rate={source.kind === "beat" ? null : 360} />
        <div className="playback-row">
          <Button size="small" onClick={togglePlayback}>
            {playing ? <Pause size={15} /> : <Play size={15} />} {playing ? "Stop replay" : "Replay beat"}
          </Button>
          <label className="playback-speed">Speed
            <select disabled={playing} value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
              <option value={.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
            </select>
          </label>
          <small>Simulated playback</small>
        </div>
      </section>
      <Assessment result={result} beatIndex={beatIndex} model={model} percentile={study.threshold_percentile} />
      <section className="panel error-panel" aria-labelledby="error-heading">
        <div className="panel-header">
          <div className="panel-heading">
            <span className="feature-icon"><Activity size={21} /></span>
            <div><h2 id="error-heading">Reconstruction error</h2><p>Squared residuals at each sample</p></div>
          </div>
        </div>
        <ErrorPlot beat={beat} cursor={cursor} setCursor={setCursor} />
      </section>
      <section className="panel high-panel" aria-labelledby="high-heading">
        <div className="panel-heading">
          <span className="feature-icon"><SlidersHorizontal size={19} /></span>
          <div><h2 id="high-heading">Largest residuals</h2><p>Jump to a sample on the trace</p></div>
        </div>
        <div className="high-list">
          {top.map(({ error, i }) => <button type="button" key={i} onClick={() => setCursor(i)}>
            <span>Sample {String(i).padStart(3, "0")}</span><strong>{mse(error)}</strong><ArrowRight size={15} />
          </button>)}
        </div>
      </section>
      {result.timing && <section className="panel timing-panel" aria-labelledby="timing-title">
        <div className="panel-heading">
          <span className="feature-icon"><Braces size={21} /></span>
          <div><h2 id="timing-title">Recording timing</h2><p>Calculated from supplied R-peak markers</p></div>
        </div>
        <dl className="timing-grid">
          <div><dt>Source sample rate</dt><dd>{result.timing.input_rate} Hz</dd></div>
          <div><dt>Duration</dt><dd>{result.timing.duration_s.toFixed(2)} s</dd></div>
          <div><dt>Analyzed beats</dt><dd>{result.beats.length} / {result.timing.marked_peaks}</dd></div>
          <div><dt>Median RR</dt><dd>{result.timing.median_rr_ms === null ? "Unavailable" : `${result.timing.median_rr_ms.toFixed(1)} ms`}</dd></div>
          <div><dt>Median rate</dt><dd>{result.timing.median_bpm === null ? "Unavailable" : `${result.timing.median_bpm.toFixed(1)} bpm`}</dd></div>
        </dl>
        {result.source.omitted > 0 && <p className="note">{result.source.omitted} marked peaks had a flat or incomplete window.</p>}
        {result.timing.rr_ms.length > 0 && <details className="rr-details"><summary>RR intervals ({result.timing.rr_ms.length})</summary>
          <ol>{result.timing.rr_ms.map((value, i) => <li key={i}>{value.toFixed(1)} ms</li>)}</ol>
        </details>}
      </section>}
    </div>
  );
}

function Assessment({ result, beatIndex, model, percentile }: {
  result: Analysis; beatIndex: number; model: ModelResult; percentile: number;
}) {
  const beat = result.beats[beatIndex]!;
  return (
    <aside className="panel assessment" aria-label="Beat assessment">
      <div className="panel-heading">
        <span className="feature-icon"><CircleDot size={21} /></span>
        <div><h2>Beat assessment</h2><p>{model.name}</p></div>
      </div>
      <div className={`assessment-status ${beat.flagged ? "status-flagged" : "status-reference"}`}>
        {beat.flagged ? <TriangleAlert size={19} /> : <BadgeCheck size={19} />}
        <div><strong>{beat.flagged ? "Above threshold" : "Within threshold"}</strong>
          <span>{beat.flagged ? "Elevated reconstruction error" : "Reconstruction error in range"}</span></div>
      </div>
      <dl className="assessment-values">
        <div><dt>Reconstruction MSE</dt><dd>{mse(beat.mse)}</dd></div>
        <div><dt>Validation threshold</dt><dd>{mse(result.threshold)}</dd></div>
      </dl>
      <div className="assessment-rank">
        <div><h3>Reference percentile</h3><b>{beat.percentile.toFixed(1)}<small>%</small></b></div>
        <div className="rank-track" aria-hidden="true"><span style={{ width: `${beat.percentile}%` }} />
          <i style={{ left: `${percentile}%` }} /></div>
        <p>Compared with reference beats in the validation cohort.</p>
      </div>
      <div className="assessment-foot"><FlaskConical size={15} /> Research and education only</div>
    </aside>
  );
}
