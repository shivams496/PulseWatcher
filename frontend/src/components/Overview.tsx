import { ArrowRight, Play } from "lucide-react";
import type { Analysis } from "../lib/api";
import { HeartExplorer } from "./HeartExplorer";
import { Button } from "./ui/button";

export function Overview({ result, beatIndex, busy, openAnalysis, openPlayback }: {
  result?: Analysis; beatIndex: number; busy: boolean; openAnalysis: () => void; openPlayback: () => void;
}) {
  const beat = busy ? undefined : result?.beats[beatIndex];
  const source = result?.source;
  return <section className="observatory" aria-labelledby="overview-title">
    <div className="intro">
      <span className="eyebrow">ECG research lab</span>
      <h1 id="overview-title">Inside a<br/><span>heartbeat.</span></h1>
      <p>Follow a single ECG beat. See what each model reconstructs and where it misses the signal.</p>
      <Button variant="primary" onClick={openAnalysis}>Explore ECG analysis <ArrowRight size={19}/></Button>
    </div>
    <HeartExplorer />
    <div className="now-playing">
      <div className="cue"><span className="pulse-dot"/>Selected beat</div>
      {beat && source ? <>
        <h2>{source.kind === "demo" ? `Record ${source.record}` : `Beat ${beatIndex + 1}`}</h2>
        <p>{source.kind === "demo" ? `MIT-BIH · Lead MLII · ${source.annotation}` : "Uploaded recording"}</p>
        <svg className="preview-wave" key={beat.position + ":" + source.record} viewBox="0 0 260 84" role="img" aria-label="Selected normalized ECG beat">
          <path d="M0 42H260 M130 0V84" stroke="var(--line-strong)" strokeDasharray="2 5"/>
          <polyline points={beat.input.map((v, i) => `${i * 260 / (beat.input.length - 1)},${79 - 74 * v}`).join(" ")}
            fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" pathLength="1"/>
        </svg>
        <button className="preview-play" type="button" onClick={openPlayback}><Play size={14} fill="currentColor"/> Replay beat</button>
      </> : <p>Choose a signal in the workspace below.</p>}
    </div>
    <div className="stage-foot"><span>Research use only</span><span>Illustrative anatomy · <a href="https://mint.gg/free-3d-models/anatomical-human-heart" target="_blank" rel="noreferrer">Mint</a></span></div>
  </section>;
}
