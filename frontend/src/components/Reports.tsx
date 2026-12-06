import { ArrowUpRight, Download, FileText } from "lucide-react";
import type { Study } from "../lib/api";
import type { Entry } from "../lib/session";
import { sessionTime } from "../lib/session";
import { SignalChart } from "./SignalChart";
import { Assessment, BeatPicker, traceSource } from "./BeatDetails";
import { Button } from "./ui/button";

export function Reports({ entry, rows, study, beatIndex, pickBeat, open, loading, reporting, error, exportReport }: {
  entry: Entry | null; rows: Entry[]; study: Study; beatIndex: number; pickBeat: (index: number) => void;
  open: (entry: Entry) => void; loading: boolean; reporting: boolean; error: string; exportReport: () => void;
}) {
  if (loading) return <div className="panel skeleton scope-skeleton" role="status" aria-label="Loading report preview" />;
  if (error || !entry) return <div className="panel empty-state">
    <span className="feature-icon"><FileText size={22} /></span><h2>Analysis required</h2>
    <p>{error || "Analyze a sample to create a report."}</p>
    <Button asChild><a href="#analysis">Open ECG analysis</a></Button>
  </div>;

  const { result, at } = entry;
  const beat = result.beats[beatIndex]!;
  const recent = rows.filter((row) => row.id !== entry.id).slice(0, 5);
  return <section className="view" aria-label="Report workspace">
    <div className="workspace-grid">
      <section className="panel scope-panel report-panel">
        <div className="panel-header">
          <div className="panel-heading"><span className="feature-icon"><FileText size={20} /></span>
            <div><h2>Selected beat report</h2><p>{traceSource(result, beat)}</p></div>
          </div>
          <Button variant="primary" onClick={exportReport} disabled={reporting} aria-busy={reporting}>
            <Download size={16} /> {reporting ? "Preparing PDF…" : "Download PDF"}
          </Button>
        </div>
        <div className="report-meta">
          <span>Analysis <time dateTime={at.toISOString()}>{sessionTime.format(at)}</time></span>
          <span>Release <b>{result.version}</b></span>
        </div>
        <BeatPicker result={result} beatIndex={beatIndex} pickBeat={pickBeat} />
        <SignalChart beat={beat} cursor={Math.floor(beat.input.length / 2)} setCursor={() => {}}
          inspect={false} rate={result.source.kind === "beat" ? null : (result.timing?.model_rate ?? result.source.rate)} />
        <p className="note">The PDF includes the beat reconstruction, sample residuals, assessment, study metrics and research limitations.</p>
      </section>
      <Assessment result={result} beatIndex={beatIndex} study={study} />
    </div>
    {recent.length > 0 && <section className="panel history-panel">
      <div className="panel-heading"><span className="feature-icon"><FileText size={19} /></span>
        <div><h2>Recent analyses</h2><p>Choose another run to preview and export.</p></div>
      </div>
      <div className="report-list">
        {recent.map((row) => <button key={row.id} type="button" onClick={() => open(row)}>
          <strong>{row.source}</strong><span>{study.models[row.result.model].name}</span>
          <time dateTime={row.at.toISOString()}>{sessionTime.format(row.at)}</time><ArrowUpRight size={15} />
        </button>)}
      </div>
    </section>}
  </section>;
}
