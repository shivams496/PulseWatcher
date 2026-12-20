import { HeartExplorer } from "./HeartExplorer";
import { AudioWaveform, Pause, Play, RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Analysis, Study } from "../lib/api";
import { SignalChart } from "./SignalChart";
import { Assessment, BeatPicker, traceSource } from "./BeatDetails";
import { Button } from "./ui/button";

type Status = "ready" | "playing" | "paused" | "complete";

export function Playback({ result, beatIndex, study, pickBeat }: {
  result: Analysis; beatIndex: number; study: Study; pickBeat: (index: number) => void;
}) {
  const [status, setStatus] = useState<Status>("ready");
  const [speed, setSpeed] = useState(.25);
  const [sample, setSample] = useState(-1);
  const playhead = useRef(0);
  const beat = result.beats[beatIndex]!;
  const count = beat.input.length;
  const rate = result.source.kind === "beat" ? null : (result.timing?.model_rate ?? result.source.rate);
  const replayRate = rate ?? 360;

  useEffect(() => {
    if (status !== "playing") return;
    let frame = 0;
    let previous: number | undefined;
    let rendered = -1;

    function animate(now: number) {
      if (previous !== undefined) playhead.current += (now - previous) * speed * replayRate / 1000;
      previous = now;
      const position = Math.min(count - 1, Math.floor(playhead.current));
      if (position !== rendered) {
        setSample(position);
        rendered = position;
      }
      if (position === count - 1) setStatus("complete");
      else frame = requestAnimationFrame(animate);
    }

    frame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frame);
  }, [status, speed, count, replayRate]);

  function reset() {
    playhead.current = 0;
    setSample(-1);
    setStatus("ready");
  }

  function toggle() {
    if (status === "playing") setStatus("paused");
    else {
      if (status !== "paused") {
        playhead.current = 0;
        setSample(0);
      }
      setStatus("playing");
    }
  }

  const label = { ready: "Ready", playing: "Playing", paused: "Paused", complete: "Complete" }[status];
  return <div className="workspace-grid">
    <section className="panel scope-panel" aria-labelledby="simulation-trace">
      <div className="panel-header">
        <div className="panel-heading"><span className="feature-icon"><AudioWaveform size={20} /></span>
          <div><h2 id="simulation-trace">Playback trace</h2><p>{traceSource(result, beat)}</p></div>
        </div>
        <span className="source-tag simulation-tag"><span /> Simulated playback</span>
      </div>
      <BeatPicker result={result} beatIndex={beatIndex} pickBeat={pickBeat} />
      <SignalChart beat={beat} cursor={Math.max(0, sample)} setCursor={() => {}} rate={rate} inspect={false} reveal={sample} />
      <div className="simulation-progress">
        <label htmlFor="playback-progress">Playback progress</label>
        <progress id="playback-progress" max={count} value={sample + 1} />
        <output aria-live="off">{sample + 1} / {count} samples</output>
      </div>
      <div className="playback-row">
        <Button variant="primary" onClick={toggle}>
          {status === "playing" ? <Pause size={16} /> : <Play size={16} />}
          {status === "playing" ? "Pause" : status === "paused" ? "Resume" : status === "complete" ? "Replay" : "Start playback"}
        </Button>
        <Button onClick={reset} disabled={status === "ready"}><RotateCcw size={15} /> Reset</Button>
        <div className="playback-speed"><label htmlFor="playback-speed">Speed</label>
          <select id="playback-speed" value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
            <option value={.1}>0.1×</option><option value={.25}>0.25×</option>
            <option value={.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
          </select>
        </div>
        <span className={`playback-status ${status === "playing" ? "is-playing" : ""}`} role="status"><i />{label}</span>
      </div>
      <p className="note">Playback uses a completed analysis. The assessment is shown once the full beat is visible.</p>
    </section>
    <div className="playback-side"><HeartExplorer progress={Math.max(0, sample) / (count - 1)}/><Assessment result={result} beatIndex={beatIndex} study={study} pending={status !== "complete"} /></div>
  </div>;
}
