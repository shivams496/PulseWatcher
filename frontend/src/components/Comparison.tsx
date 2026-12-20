import { useEffect, useState } from "react";
import { analyzeFile, getExample, type Analysis, type Beat, type ModelKey, type Study, type Upload } from "../lib/api";
import { mse, percent } from "../lib/utils";
import { BeatPicker, traceSource } from "./BeatDetails";
import { Button } from "./ui/button";

function Overlay({ beat, cursor, low, high, change }: {
  beat: Beat; cursor: number; low: number; high: number; change: (i: number) => void;
}) {
  const x = (i: number) => 600 * i / (beat.input.length - 1);
  const y = (v: number) => 204 - 188 * (v - low) / (high - low);
  return <div className="overlay">
    <svg role="img" aria-label="Aligned ECG and model reconstruction" viewBox="0 0 600 220" preserveAspectRatio="none">
      <path d={`M${x(cursor)} 0V220`} stroke="var(--muted)" strokeDasharray="3 4"/>
      {[beat.input, beat.reconstruction].map((values, j) => <g key={j} color={j ? "var(--fit)" : "var(--wave)"}>
        <polyline points={values.map((v, i) => `${x(i)},${y(v)}`).join(" ")} strokeDasharray={j ? "6 4" : undefined}
          fill="none" stroke="currentColor" strokeWidth={2} vectorEffect="non-scaling-stroke"/>
        <circle cx={x(cursor)} cy={y(values[cursor]!)} r={5} fill="currentColor"/>
      </g>)}
    </svg>
    <input type="range" min={0} max={beat.input.length - 1} aria-label="Shared cursor" value={cursor}
      onChange={e => change(+e.target.value)} />
  </div>;
}

export function Comparison({ result, beatIndex, pickBeat, study, upload }: {
  result: Analysis; beatIndex: number; pickBeat: (index: number) => void; study: Study; upload: Upload | null;
}) {
  const [key, choose] = useState<ModelKey>(result.model === "patch" ? "lstm" : "patch");
  const [other, setOther] = useState<Analysis | null>(null);
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  const [cursor, change] = useState(93);
  const { source } = result;
  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    setError("");
    setOther(null);
    const job = upload ? analyzeFile(upload, key, () => {}, signal)
      : getExample(source.population!, source.example! - 1, key, signal);
    job.then(data => {
      if (signal.aborted) return;
      if (data.version !== result.version || data.model !== key || data.beats.length !== result.beats.length ||
        data.beats.some((beat, i) => beat.position !== result.beats[i]!.position ||
          beat.input.length !== result.beats[i]!.input.length ||
          beat.input.some((v, j) => v !== result.beats[i]!.input[j]))) {
        throw new Error("These beats could not be aligned. Run the analysis again.");
      }
      setOther(data);
    }).catch(reason => { if (!signal.aborted) setError(reason.message || "Comparison unavailable."); });
    return () => controller.abort();
  }, [result, source, key, attempt, upload]);
  const a = result.beats[beatIndex]!;
  const b = other?.model === key ? other.beats[beatIndex] : null;
  const low = Math.min(0, ...a.reconstruction, ...(b?.reconstruction ?? []));
  const high = Math.max(1, ...a.reconstruction, ...(b?.reconstruction ?? []));
  return <section className="panel comparison-panel">
    <div className="panel-header">
      <div><h2>Same beat, shared cursor</h2><p className="note">{traceSource(result, a)}</p></div>
      <label className="model-field">Compare with
        <select value={key} onChange={e => choose(e.target.value as ModelKey)}>
          {Object.entries(study.models).filter(([id]) => id !== result.model).map(([id, row]) =>
            <option key={id} value={id}>{row.name}</option>)}
        </select>
      </label>
    </div>
    <BeatPicker result={result} beatIndex={beatIndex} pickBeat={pickBeat} />
    {upload && <p className="note">Comparing models sends this CSV to the same analysis server again.</p>}
    {error ? <div role="alert">{error} <Button onClick={() => retry(attempt + 1)}>Retry</Button></div> :
      !other || !b ? <p role="status">Aligning reconstructions…</p> : <>
        <div className="compare-caption"><span><i className="legend-observed" /> Observed</span>
          <span><i className="legend-fit" /> Reconstructed</span>
          <span>Sample {cursor} · Observed {a.input[cursor]!.toFixed(4)}</span></div>
        <div className="paired">
          {[result, other].map(item => {
            const beat = item.beats[beatIndex]!;
            return <div key={item.model}>
              <h3>{study.models[item.model].name}</h3>
              <Overlay {...{ beat, cursor, low, high, change }}/>
              <div className="compare-caption"><strong className={beat.flagged ? "flag-text" : "within-text"}>
                {beat.flagged ? "Above threshold" : "Within threshold"}</strong>
                <span>Reconstruction at {cursor} · {beat.reconstruction[cursor]!.toFixed(4)}</span></div>
              <p className="note">Mean squared error {mse(beat.mse)} · Threshold {mse(item.threshold)}</p>
              <p className="note">False alarms on reference beats · MIT-BIH {percent(study.models[item.model].test.fpr)}
                {study.models[item.model].external && ` · INCART ${percent(study.models[item.model].external!.fpr)}`}</p>
            </div>;
          })}
        </div>
        {(key === "patch" || result.model === "patch") && <p className="model-caution">
          Experimental · Patch LSTM redraws the central peak more closely on our examples but produces many false alarms on INCART.
        </p>}
        <p className="compare-verdict">{a.flagged === b.flagged ? "The two models agree." : "The models disagree."} Each threshold is calibrated separately. Neither result establishes a diagnosis.</p>
        <p className="note">Both plots use the same normalized amplitude range. Drag either plot or use the arrow keys. PDF export uses the primary model.</p>
      </>}
  </section>;
}
