import { ArrowLeft, ArrowRight, Maximize, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import type { PointerEvent } from "react";
import type { Beat } from "../lib/api";
import { mse } from "../lib/utils";
import { Button } from "./ui/button";

const X = 800;
const Y = 286;
const PAD = 12;
const GRID_X = Array.from({ length: 21 }, (_, i) => i * X / 20);
const GRID_Y = Array.from({ length: 17 }, (_, i) => PAD + i * (Y - PAD * 2) / 16);
const clamp = (value: number, start: number, end: number) => Math.min(end, Math.max(start, value));

export function SignalChart({ beat, cursor, setCursor, reveal = null, rate, highlight = false, inspect = true }: {
  beat: Beat;
  cursor: number;
  setCursor: (sample: number) => void;
  reveal?: number | null;
  rate: number | null;
  highlight?: boolean;
  inspect?: boolean;
}) {
  const plotId = useId();
  const [level, setLevel] = useState(0);
  const [offset, setOffset] = useState(0);
  const [hover, setHover] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [visible, setVisible] = useState({ input: true, reconstruction: true });
  const drag = useRef<{ x: number; offset: number; width: number } | null>(null);
  const last = beat.input.length - 1;
  const canInspect = inspect && reveal === null;
  const span = Math.ceil(last / 2 ** (canInspect ? level : 0));
  const start = clamp(offset, 0, last - span);
  const end = start + span;
  const shown = reveal === null ? end : Math.min(end, reveal);
  const active = clamp(reveal ?? cursor, start, end);
  const low = Math.min(0, ...beat.reconstruction);
  const high = Math.max(1, ...beat.reconstruction);
  const y = (v: number) => Y - PAD - (v - low) / (high - low) * (Y - 2 * PAD);
  const x = (i: number) => (i - start) / span * X;
  const pointString = (samples: number[]) => shown < start ? "" : samples.slice(start, shown + 1)
    .map((v, i) => `${x(i + start).toFixed(2)},${y(v).toFixed(2)}`).join(" ");
  const inputs = pointString(beat.input);
  const fitted = pointString(beat.reconstruction);
  const ticks = Array.from({ length: 5 }, (_, i) => Math.round(start + i * span / 4));
  const center = Math.floor(last / 2);
  const fiducial = rate !== null && start <= center && shown >= center;

  useEffect(() => {
    if (canInspect && (cursor < start || cursor > end)) setOffset(clamp(cursor - Math.floor(span / 2), 0, last - span));
  }, [canInspect, cursor, start, end, last, span]);

  function zoom(next: number) {
    const width = Math.ceil(last / 2 ** next);
    setLevel(next);
    setOffset(clamp(cursor - Math.floor(width / 2), 0, last - width));
  }

  function pan(next: number) {
    const nextOffset = clamp(next, 0, last - span);
    setOffset(nextOffset);
    setCursor(clamp(cursor, nextOffset, nextOffset + span));
  }

  function scrub(event: PointerEvent<HTMLDivElement>) {
    if (!canInspect) return;
    if (drag.current) {
      const held = drag.current;
      pan(held.offset - Math.round((event.clientX - held.x) / held.width * span));
      return;
    }
    if (event.pointerType === "touch" && event.type === "pointermove") return;
    const box = event.currentTarget.getBoundingClientRect();
    const fraction = clamp((event.clientX - box.left) / box.width, 0, 1);
    setCursor(Math.round(start + fraction * span));
  }

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (!canInspect || event.button !== 0) return;
    scrub(event);
    if (level === 0) return;
    drag.current = { x: event.clientX, offset: start, width: event.currentTarget.clientWidth };
    event.currentTarget.setPointerCapture(event.pointerId);
    setDragging(true);
  }

  function stopPan() {
    drag.current = null;
    setDragging(false);
  }

  return (
    <>
      <div className="chart-topline">
        <div className="chart-legend" aria-label="Waveform series">
          <button type="button" aria-pressed={visible.input} onClick={() => setVisible({ ...visible, input: !visible.input })}>
            <i className="legend-observed" /> Observed signal
          </button>
          <button type="button" aria-pressed={visible.reconstruction}
            onClick={() => setVisible({ ...visible, reconstruction: !visible.reconstruction })}>
            <i className="legend-fit" /> Reconstructed
          </button>
        </div>
        {inspect && <div className="chart-actions" aria-label="Waveform viewport">
          {level > 0 && <>
            <Button variant="ghost" size="icon" aria-label="Pan left" title="Pan left" disabled={start === 0}
              onClick={() => pan(start - Math.ceil(span / 4))}><ArrowLeft size={15} /></Button>
            <Button variant="ghost" size="icon" aria-label="Pan right" title="Pan right" disabled={end === last}
              onClick={() => pan(start + Math.ceil(span / 4))}><ArrowRight size={15} /></Button>
          </>}
          <Button variant="ghost" size="icon" aria-label="Zoom out" title="Zoom out" disabled={level === 0}
            onClick={() => zoom(level - 1)}><ZoomOut size={16} /></Button>
          <Button variant="ghost" size="icon" aria-label="Zoom in around inspected sample" title="Zoom in"
            disabled={level === 2} onClick={() => zoom(level + 1)}><ZoomIn size={16} /></Button>
          <Button variant="ghost" size="icon" aria-label="Reset viewport" title="Reset viewport"
            disabled={level === 0} onClick={() => zoom(0)}><Maximize size={15} /></Button>
        </div>}
      </div>
      <figure className="scope" aria-label="Observed and reconstructed ECG by sample">
        <div className="axis-title">Normalized amplitude</div>
        <div className="scope-chart">
          <div className="scope-y" aria-hidden="true">
            {[1, .75, .5, .25, 0].map((fraction) => <span key={fraction}>{(low + fraction * (high - low)).toFixed(2)}</span>)}
          </div>
          <div className="scope-center">
            <div className={`scope-plot trace-plot ${!canInspect ? "trace-replay" : level > 0 ? "trace-pannable" : ""} ${dragging ? "trace-dragging" : ""}`}
              onPointerEnter={() => setHover(true)} onPointerLeave={() => setHover(false)}
              onPointerMove={scrub} onPointerDown={startPan} onPointerUp={stopPan} onPointerCancel={stopPan}
              onLostPointerCapture={stopPan}>
              <svg viewBox={`0 0 ${X} ${Y}`} preserveAspectRatio="none" aria-hidden="true">
                <defs>
                  <linearGradient id={plotId} x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="var(--wave)" stopOpacity=".16" />
                    <stop offset="100%" stopColor="var(--wave)" stopOpacity=".015" />
                  </linearGradient>
                </defs>
                {GRID_X.map((px, i) => <line key={px} x1={px} x2={px} y1={0} y2={Y} className={i % 5 === 0 ? "chart-grid-major" : "chart-grid"} />)}
                {GRID_Y.map((py, i) => <line key={py} x1={0} x2={X} y1={py} y2={py} className={i % 4 === 0 ? "chart-grid-major" : "chart-grid"} />)}
                {visible.input && inputs && <polygon points={`0,${Y} ${inputs} ${x(shown)},${Y}`} fill={`url(#${plotId})`} />}
                {fiducial && <line x1={x(center)} x2={x(center)} y1="0" y2={Y} className="fiducial" />}
                {highlight && <rect className="trace-highlight" x={x(active - .5)} width={X / span}
                  y={0} height={Y} />}
                {visible.reconstruction && <polyline points={fitted} className="trace fit" />}
                {visible.input && <polyline points={inputs} className="trace observed" />}
                {shown >= 0 && <>
                  <line x1={x(active)} x2={x(active)} y1="0" y2={Y} className="cursor-line" />
                  {canInspect && (visible.input || visible.reconstruction) && <line
                    x1="0" x2={X} y1={y((visible.input ? beat.input : beat.reconstruction)[active]!)}
                    y2={y((visible.input ? beat.input : beat.reconstruction)[active]!)} className="cursor-line horizontal" />}
                  {visible.input && <circle cx={x(active)} cy={y(beat.input[active]!)} r="4" className="cursor-dot" />}
                  {visible.reconstruction && canInspect && <circle cx={x(active)} cy={y(beat.reconstruction[active]!)}
                    r="3.2" className="cursor-fit" />}
                </>}
              </svg>
              {fiducial && <span className="fiducial-label" style={{ left: `${100 * x(center) / X}%` }}>Beat center</span>}
              {canInspect && hover && !dragging && <div className={`sample-tooltip ${x(active) > X * .65 ? "tooltip-left" : ""}`}
                style={{ left: `${100 * x(active) / X}%` }}>
                <b>Sample {active}</b>
                <span>Observed {beat.input[active]!.toFixed(4)}</span>
                <span>Reconstructed {beat.reconstruction[active]!.toFixed(4)}</span>
                <span>Squared error {mse(beat.residual[active]!)}</span>
              </div>}
            </div>
            <div className="scope-x" aria-hidden="true">
              {ticks.map((i) => <span key={i}>{rate ? Math.round((i - center) * 1000 / rate) : i}</span>)}
            </div>
          </div>
        </div>
        <figcaption className="scope-caption">
          <span>{rate ? "Time from beat center (ms)" : "Model sample index"}</span>
          <span>{canInspect && level !== 0 ? `Samples ${start}–${end} · ${2 ** level}×` : `${beat.input.length} samples${rate ? ` · ${rate} Hz` : ""}`}</span>
        </figcaption>
      </figure>
      {canInspect && <div className="inspection-strip">
        <div className="scrub">
          <label htmlFor={`${plotId}-cursor`}>Inspect sample</label>
          <input id={`${plotId}-cursor`} type="range" min={start} max={end} value={active}
            onChange={(event) => setCursor(Number(event.target.value))} />
          <output htmlFor={`${plotId}-cursor`}>{active}</output>
        </div>
        <dl className="scrub-values">
          <div><dt>Observed</dt><dd>{beat.input[active]!.toFixed(4)}</dd></div>
          <div><dt>Reconstruction</dt><dd>{beat.reconstruction[active]!.toFixed(4)}</dd></div>
          <div><dt>Squared residual</dt><dd>{mse(beat.residual[active]!)}</dd></div>
        </dl>
      </div>}
    </>
  );
}

export function ErrorPlot({ beat, cursor, setCursor, heatmap = false }: {
  beat: Beat; cursor: number; setCursor: (sample: number) => void; heatmap?: boolean;
}) {
  const peak = Math.max(...beat.residual) || 1;
  const length = beat.residual.length;
  const step = 600 / length;

  function inspectSample(event: PointerEvent<SVGSVGElement>) {
    if (event.pointerType === "touch" && event.type === "pointermove") return;
    const box = event.currentTarget.getBoundingClientRect();
    setCursor(clamp(Math.floor((event.clientX - box.left) * length / box.width), 0, length - 1));
  }

  return (
    <figure className="error-figure">
      {heatmap && <svg className="heatmap-strip" viewBox="0 0 600 23" preserveAspectRatio="none"
        role="img" aria-label="Reconstruction error heatmap" onPointerMove={inspectSample} onPointerDown={inspectSample}>
        {beat.residual.map((value, i) => {
          const ratio = value / peak;
          const color = ratio > .7 ? "var(--negative)" : ratio > .27 ? "var(--warning)" : "var(--wave)";
          return <rect key={i} x={i * step} y="1" width={step * .96} height="21" fill={color}
            opacity={.12 + Math.sqrt(ratio) * .88} />;
        })}
        <line x1={(cursor + .5) * step} x2={(cursor + .5) * step} y1="0" y2="23" className="heatmap-cursor" />
      </svg>}
      <svg className="error-bars" viewBox="0 0 600 98" preserveAspectRatio="none" role="img"
        aria-label="Squared reconstruction error by sample" onPointerMove={inspectSample} onPointerDown={inspectSample}>
        {[20, 45, 70, 95].map((y) => <line key={y} x1="0" x2="600" y1={y} y2={y} className="chart-grid" />)}
        {beat.residual.map((value, i) => <rect key={i} x={i * step} y={95 - 83 * value / peak}
          width={step * .8} height={83 * value / peak}
          className={i === cursor ? "error-bar-active" : value > beat.mse ? "error-bar-high" : "error-bar"} />)}
        <line x1={(cursor + .5) * step} x2={(cursor + .5) * step} y1="0" y2="98" className="cursor-line" />
        <line x1="0" x2="600" y1={95 - 83 * beat.mse / peak} y2={95 - 83 * beat.mse / peak} className="mean-line" />
      </svg>
      <figcaption><span>Sample 0</span><span>Dashed line · Beat mean error</span><span>{length - 1}</span></figcaption>
      {heatmap && <div className="heat-legend"><span>Low residual</span><i /><span>High residual</span><small>Relative to this beat</small></div>}
    </figure>
  );
}
