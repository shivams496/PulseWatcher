import { HeartPulse, Minus, Plus, RotateCcw, RotateCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { HeartControls } from "./heartRenderer";
import { Button } from "./ui/button";

export function HeartExplorer() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const controls = useRef<HeartControls | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [rotating, setRotating] = useState(false);

  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const abort = new AbortController();
    void import("./heartRenderer").then(({ createHeartRenderer }) => createHeartRenderer(element, abort.signal))
      .then((next) => {
        if (abort.signal.aborted) { next.dispose(); return; }
        controls.current = next; setReady(true);
      }).catch((error: unknown) => { if (!abort.signal.aborted) { console.warn("Anatomy viewer unavailable", error); setFailed(true); } });
    return () => { abort.abort(); controls.current?.dispose(); controls.current = null; };
  }, []);

  function reset() { controls.current?.reset(); setRotating(false); }
  function rotate() { controls.current?.rotate(!rotating); setRotating(!rotating); }

  return <section className="panel anatomy-panel" aria-labelledby="anatomy-title">
    <div className="panel-header">
      <div className="panel-heading">
        <span className="feature-icon anatomy-icon"><HeartPulse size={20} /></span>
        <div><h2 id="anatomy-title">Cardiac anatomy</h2><p>Interactive anatomical illustration</p></div>
      </div>
      <Button size="icon" variant="ghost" aria-label="Reset heart view" onClick={reset} disabled={!ready}><RotateCcw size={17} /></Button>
    </div>
    <div className="anatomy-stage">
      <div className="anatomy-orbit" aria-hidden="true" />
      <div className="anatomy-orbit anatomy-orbit-secondary" aria-hidden="true" />
      {!ready && <div className="anatomy-fallback"><img src="/heart-poster.png" alt="Anatomical heart illustration" />{failed && <p>3D rendering unavailable on this device.</p>}</div>}
      <canvas ref={canvas} aria-label="Interactive textured heart illustration. Use arrow keys to rotate and plus or minus to zoom." role="img" tabIndex={ready ? 0 : -1} className="heart-canvas" data-ready={ready} aria-hidden={!ready} />
      {!ready && !failed && <p className="anatomy-loading" role="status">Loading 3D model…</p>}
      <span className="anatomy-label">ILLUSTRATIVE<br /> NOT PATIENT-SPECIFIC</span>
    </div>
    <div className="anatomy-controls">
      <Button size="icon" aria-label="Zoom out heart" disabled={!ready} onClick={() => controls.current?.zoom(1.22)}><Minus size={16}/></Button>
      <Button size="small" aria-pressed={rotating} disabled={!ready} onClick={rotate}><RotateCw size={15}/> Auto rotate</Button>
      <Button size="icon" aria-label="Zoom in heart" disabled={!ready} onClick={() => controls.current?.zoom(.82)}><Plus size={16}/></Button>
    </div>
    <p className="anatomy-caption">Drag to rotate · Scroll or use controls to zoom</p>
    <p className="anatomy-credit">Educational model by <a href="https://mint.gg/free-3d-models/anatomical-human-heart" target="_blank" rel="noreferrer">Mint (CC0)</a>. Not clinically validated.</p>
  </section>;
}
