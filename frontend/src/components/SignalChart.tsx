import { CircleHelp, ScanLine, ZoomIn, ZoomOut } from "lucide-react";
import { useId, useState } from "react";
import type { PointerEvent } from "react";
import type { Beat } from "../lib/api";
import { Button } from "./ui/button";

const X = 800;
const Y = 250;
const GRID_X = Array.from({ length: 21 }, (_, i) => i * X / 20);
const GRID_Y = Array.from({ length: 11 }, (_, i) => i * Y / 10);

export function SignalChart({ beat, cursor, setCursor, reveal, rate }: {
  beat: Beat;
  cursor: number;
  setCursor: (sample: number) => void;
  reveal: number | null;
  rate: number | null;
}) {
  const plotId = useId();
  const [zoom, setZoom] = useState(false);
  const [center, setCenter] = useState(93);
  const [visible, setVisible] = useState({ input: true, reconstruction: true });
  const last = beat.input.length - 1;
  const start = zoom && reveal === null ? Math.max(0, Math.min(last - 92, center - 46)) : 0;
  const end = zoom && reveal === null ? start + 92 : last;
  const shown = reveal === null ? end : Math.max(0, reveal);
  const low = Math.min(0, ...beat.reconstruction);
  const high = Math.max(1, ...beat.reconstruction);
  const y = (v: number) => Y - (v - low) / (high - low) * Y;
  const x = (i: number) => (i - start) / (end - start) * X;
  const points = (samples: number[]) => samples.slice(start, shown + 1)
    .map((v, i) => `${x(i + start).toFixed(2)},${y(v).toFixed(2)}`).join(" ");
  const inputs = points(beat.input);
  const fitted = points(beat.reconstruction);
  const active = Math.min(shown, Math.max(start, cursor));
  const tickIndexes = Array.from({ length: 5 }, (_, i) => Math.round(start + i * (end - start) / 4));
  const fiducial = rate !== null && start <= 93 && shown >= 93;

  function scrub(event: PointerEvent<HTMLDivElement>) {
    if (reveal !== null || (event.pointerType === "touch" && event.buttons === 0)) return;
    const box = event.currentTarget.getBoundingClientRect();
    const proportion = Math.max(0, Math.min(1, (event.clientX - box.left) / box.width));
    setCursor(Math.round(start + proportion * (end - start)));
  }

  return (
    <>
      <div className="chart-topline">
        <div className="chart-legend" aria-label="Waveform series">
          <button type="button" aria-pressed={visible.input} onClick={() => setVisible({ ...visible, input: !visible.input })}>
            <i className="legend-observed" /> Observed
          </button>
          <button type="button" aria-pressed={visible.reconstruction}
            onClick={() => setVisible({ ...visible, reconstruction: !visible.reconstruction })}>
            <i className="legend-fit" /> Reconstructed
          </button>
        </div>
        <div className="chart-actions">
          <Button variant="ghost" size="icon" aria-label={zoom ? "Zoom out" : "Zoom in around inspected sample"}
            aria-pressed={zoom} disabled={reveal !== null} onClick={() => { setCenter(cursor); setZoom(!zoom); }}>
            {zoom ? <ZoomOut size={17} /> : <ZoomIn size={17} />}
          </Button>
        </div>
      </div>
      <figure className="scope" aria-label="Observed and reconstructed ECG by sample">
        <div className="axis-title">Normalized amplitude</div>
        <div className="scope-chart">
          <div className="scope-y" aria-hidden="true">
            {[1, .75, .5, .25, 0].map((value) => <span key={value}>{(low + value * (high - low)).toFixed(2)}</span>)}
          </div>
          <div className="scope-center">
            <div className="scope-plot" onPointerMove={scrub} onPointerDown={scrub}>
              <svg viewBox={`0 0 ${X} ${Y}`} preserveAspectRatio="none" aria-hidden="true">
                <defs>
                  <linearGradient id={plotId} x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="var(--wave)" stopOpacity=".15" />
                    <stop offset="100%" stopColor="var(--wave)" stopOpacity=".015" />
                  </linearGradient>
                </defs>
                {GRID_X.map((px, i) => <line key={px} x1={px} x2={px} y1={0} y2={Y} className={i % 5 === 0 ? "chart-grid-major" : "chart-grid"} />)}
                {GRID_Y.map((py, i) => <line key={py} x1={0} x2={X} y1={py} y2={py} className={i % 5 === 0 ? "chart-grid-major" : "chart-grid"} />)}
                {visible.input && <polygon points={`0,${Y} ${inputs} ${x(shown)},${Y}`} fill={`url(#${plotId})`} />}
                {fiducial && <line x1={x(93)} x2={x(93)} y1="0" y2={Y} className="fiducial" />}
                {visible.reconstruction && <polyline points={fitted} className="trace fit" />}
                {visible.input && <polyline points={inputs} className="trace observed" />}
                <line x1={x(active)} x2={x(active)} y1="0" y2={Y} className="cursor-line" />
                {visible.input && <circle cx={x(active)} cy={y(beat.input[active]!)} r="4" className="cursor-dot" />}
              </svg>
              {fiducial && <span className="fiducial-label" style={{ left: `${100 * x(93) / X}%` }}>Beat center</span>}
            </div>
            <div className="scope-x" aria-hidden="true">
              {tickIndexes.map((i) => <span key={i}>{rate ? Math.round((i - 93) * 1000 / rate) : i}</span>)}
            </div>
          </div>
        </div>
        <figcaption className="scope-caption"><span>{rate ? "Time from center (ms)" : "Sample index"}</span>
          <span><ScanLine size={13} /> {beat.input.length} samples</span></figcaption>
      </figure>
      <div className="scrub">
        <label htmlFor={`${plotId}-cursor`}>Inspect sample</label>
        <input id={`${plotId}-cursor`} type="range" min={start} max={end} value={active}
          disabled={reveal !== null} onChange={(event) => setCursor(Number(event.target.value))} />
        <output htmlFor={`${plotId}-cursor`}>{active}</output>
      </div>
      <div className="scrub-values">
        <span><i className="legend-observed" /> {beat.input[active]?.toFixed(4)}</span>
        <span><i className="legend-fit" /> {beat.reconstruction[active]?.toFixed(4)}</span>
        <span className="scrub-error"><CircleHelp size={13} /> Error {beat.residual[active]?.toFixed(6)}</span>
      </div>
    </>
  );
}

export function ErrorPlot({ beat, cursor, setCursor }: {
  beat: Beat; cursor: number; setCursor: (sample: number) => void;
}) {
  const peak = Math.max(...beat.residual) || 1;
  const step = 600 / beat.residual.length;
  return (
    <figure className="error-figure">
      <svg viewBox="0 0 600 98" preserveAspectRatio="none" role="img" aria-label="Squared reconstruction error by sample"
        onPointerMove={(event) => {
          if (event.pointerType === "touch") return;
          const box = event.currentTarget.getBoundingClientRect();
          setCursor(Math.min(beat.residual.length - 1, Math.max(0, Math.floor((event.clientX - box.left) * beat.residual.length / box.width))));
        }}>
        {[20, 45, 70, 95].map((y) => <line key={y} x1="0" x2="600" y1={y} y2={y} className="chart-grid" />)}
        {beat.residual.map((value, i) => <rect key={i} x={i * step} y={95 - 83 * value / peak}
          width={step * .8} height={83 * value / peak}
          className={i === cursor ? "error-bar-active" : value > beat.mse ? "error-bar-high" : "error-bar"} />)}
        <line x1="0" x2="600" y1={95 - 83 * beat.mse / peak} y2={95 - 83 * beat.mse / peak} className="mean-line" />
      </svg>
      <figcaption><span>Sample 0</span><span>Dashed line · Beat mean error</span><span>{beat.residual.length - 1}</span></figcaption>
    </figure>
  );
}
