import { AudioWaveform, Check, CircleDot, FlaskConical, TriangleAlert } from "lucide-react";
import type { Analysis, Beat, Study } from "../lib/api";
import { mse, whole } from "../lib/utils";

export function traceSource(result: Analysis, beat: Beat) {
  const { source } = result;
  if (source.kind === "demo") {
    // WFDB annotation names describe dataset labels, not model diagnoses.
    const names: Record<string, string> = {
      L: "Left bundle branch block beat", R: "Right bundle branch block beat",
      e: "Atrial escape beat", j: "Junctional escape beat", J: "Junctional premature beat",
      E: "Ventricular escape beat", F: "Fusion of ventricular and normal beat",
      S: "Supraventricular premature beat", N: "Normal beat", A: "Atrial premature beat", a: "Aberrated atrial premature beat", V: "Premature ventricular contraction",
    };
    const symbol = source.annotation ?? "";
    const annotation = names[symbol] ? `${names[symbol]} (${symbol})` : `Annotation ${symbol || "unavailable"}`;
    return `MIT-BIH ${source.record} · Lead MLII · ${annotation} (dataset label)`;
  }
  if (source.kind === "recording") return `Annotated CSV · Source sample ${whole(beat.position)}`;
  return `Single-beat CSV · ${whole(source.samples)} input samples`;
}

export function BeatPicker({ result, beatIndex, pickBeat }: {
  result: Analysis; beatIndex: number; pickBeat: (index: number) => void;
}) {
  if (result.beats.length <= 1) return null;
  return <div className="batch-controls">
    <label>Recording beat
      <select value={beatIndex} onChange={(event) => pickBeat(Number(event.target.value))}>
        {result.beats.map((item, i) => <option key={item.position} value={i}>Beat {i + 1}{item.flagged ? " · Above threshold" : ""}</option>)}
      </select>
    </label>
    <span>{result.flagged_count} of {result.beats.length} above threshold</span>
  </div>;
}

export function Assessment({ result, beatIndex, study, pending = false }: {
  result: Analysis; beatIndex: number; study: Study; pending?: boolean;
}) {
  const beat = result.beats[beatIndex]!;
  const delta = beat.mse - result.threshold;
  const scale = Math.max(beat.mse, result.threshold) * 1.13 || 1;
  return (
    <aside className="panel assessment" aria-label="Beat assessment">
      <div className="panel-heading">
        <span className="feature-icon"><CircleDot size={18} /></span>
        <div><h2>Beat assessment</h2><p>{study.models[result.model].name}</p></div>
      </div>
      {pending ? <div className="assessment-pending">
        <AudioWaveform size={21} />
        <strong>Awaiting full beat</strong>
        <p>The saved model assessment appears after all samples have played.</p>
        <dl className="assessment-values">
          <div><dt>Model window</dt><dd>{beat.input.length} samples</dd></div>
          <div><dt>Validation threshold</dt><dd>{mse(result.threshold)}</dd></div>
          <div><dt>Release seed</dt><dd>{study.artifacts[result.model].seed}</dd></div>
        </dl>
      </div> : <>
        <div className={`assessment-status ${beat.flagged ? "status-flagged" : "status-reference"}`}>
          {beat.flagged ? <TriangleAlert size={18} /> : <Check size={18} />}
          <div><strong>{beat.flagged ? "Above threshold" : "Within threshold"}</strong>
            <span>{beat.flagged ? "The model missed more of this waveform than its usual limit." : "The reconstruction stayed within the model’s error limit."}</span></div>
        </div>
        <dl className="assessment-values">
          <div className="assessment-mse"><dt>Reconstruction MSE</dt><dd>{mse(beat.mse)}</dd></div>
          <div><dt>Validation threshold</dt><dd>{mse(result.threshold)}</dd></div>
          <div><dt>Difference</dt><dd className={beat.flagged ? "flag-text" : "within-text"}>{delta > 0 ? "+" : ""}{mse(delta)}</dd></div>
        </dl>
        <div className="threshold-meter" role="img"
          aria-label={`Reconstruction MSE ${mse(beat.mse)} compared with threshold ${mse(result.threshold)}`}>
          <div className="rank-track" aria-hidden="true">
            <span className={beat.flagged ? "flag-fill" : "within-fill"} style={{ width: `${100 * beat.mse / scale}%` }} />
            <i style={{ left: `${100 * result.threshold / scale}%` }} />
          </div>
          <div className="meter-labels"><span>Observed MSE</span><span><i /> Threshold</span></div>
        </div>
        {result.model === "patch" && <p className="model-caution">Experimental model. High false alarm rate on the external INCART dataset.</p>}
        {result.model === "lstm" && <p className="note">This model can flatten the central peak. <a href="#compare" className="text-link">Compare the same beat</a></p>}
        <div className="assessment-rank">
          <div><h3>Reference percentile</h3><b>{beat.percentile.toFixed(2)}<small>%</small></b></div>
          <p>Share of reference beats with a smaller error. This number does not measure health risk.</p>
        </div>
        <div className="assessment-rule">
          <strong>How the model scored this beat</strong>
          <p>The model tries to redraw the signal. Squaring the gap at each sample gives larger misses more weight. The average of those values is the MSE.</p>
          <p>{delta === 0 ? "The beat error equals the locked threshold." :
            `Mean squared error is ${mse(Math.abs(delta))} ${beat.flagged ? "above" : "below"} the locked threshold (${beat.residual.length} samples).`}</p>
        </div>
      </>}
      <div className="assessment-foot"><FlaskConical size={15} /> Research use only</div>
    </aside>
  );
}
