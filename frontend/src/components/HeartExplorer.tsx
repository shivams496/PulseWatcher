import { Minus, Plus, RotateCcw, RotateCw, Pause, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { HeartControls } from "./heartRenderer";
import { Button } from "./ui/button";

export function HeartExplorer({ progress }: { progress?: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const controls = useRef<HeartControls | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [rotating, setRotating] = useState(false);
  const [moving, setMoving] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const playback = progress !== undefined;
  useEffect(() => {
    const element = canvas.current!;
    const abort = new AbortController();
    function unavailable() { setFailed(true); setReady(false); controls.current?.dispose(); controls.current = null; }
    element.addEventListener("webglcontextlost", unavailable);
    void import("./heartRenderer").then(({ createHeartRenderer }) => createHeartRenderer(element, abort.signal))
      .then(next => {
        if (abort.signal.aborted) { next.dispose(); return; }
        controls.current = next; setReady(true);
      }).catch(() => { if (!abort.signal.aborted) unavailable(); });
    return () => { element.removeEventListener("webglcontextlost", unavailable); abort.abort(); controls.current?.dispose(); controls.current = null; };
  }, []);
  useEffect(() => { controls.current?.motion(moving, progress); }, [ready, moving, progress]);
  return <section className="anatomy" aria-label="Cardiac anatomy">
    <h2 className="sr-only">Cardiac anatomy</h2>
    <div className="anatomy-stage">
      <div className="orbit" aria-hidden="true" />
      {!ready && <img className="poster" src="/heart-poster.png" alt="Anatomical heart illustration" />}
      <canvas ref={canvas} aria-label="Illustrative anatomy. Use arrow keys to rotate and plus or minus to zoom." role="img"
        tabIndex={ready ? 0 : -1} className="heart-canvas" data-ready={ready} aria-hidden={!ready} />
    </div>
    <div className="anatomy-controls">
      <Button size="icon" variant="ghost" aria-label="Zoom out heart" disabled={!ready} onClick={() => controls.current?.zoom(1.16)}><Minus size={16}/></Button>
      <Button size="icon" variant="ghost" aria-label="Zoom in heart" disabled={!ready} onClick={() => controls.current?.zoom(.86)}><Plus size={16}/></Button>
      <Button size="icon" variant="ghost" aria-label="Auto rotate" aria-pressed={rotating} disabled={!ready}
        onClick={() => { controls.current?.rotate(!rotating); setRotating(!rotating); }}><RotateCw size={16}/></Button>
      <Button size="icon" variant="ghost" aria-label="Reset heart view" disabled={!ready}
        onClick={() => { controls.current?.reset(); setRotating(false); }}><RotateCcw size={16}/></Button>
      <Button size="icon" variant="ghost" aria-label={moving ? "Pause heart animation" : "Play heart animation"}
        onClick={() => setMoving(!moving)} disabled={!ready}>{moving ? <Pause size={15}/> : <Play size={15}/>}</Button>
    </div>
    <p className="anatomy-caption">{failed ? "3D rendering unavailable on this device." : !ready ? "Loading 3D model…" :
      playback ? "Illustrative cycle · Not patient-specific" : "Drag to rotate · Illustrative model"}</p>
  </section>;
}
