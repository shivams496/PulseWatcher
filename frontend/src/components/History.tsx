import { History as HistoryIcon, Trash2 } from "lucide-react";
import { useState } from "react";
import type { Analysis, ModelKey, Study } from "../lib/api";
import { whole } from "../lib/utils";
import { Button } from "./ui/button";

export type Entry = { id: number; at: Date; source: string; model: ModelKey; flags: number; count: number };

export function entry(result: Analysis): Entry {
  return {
    id: performance.now(), at: new Date(), model: result.model, flags: result.flagged_count,
    count: result.beats.length, source: result.source.kind === "demo"
      ? `MIT-BIH ${result.source.record} · Sample ${result.source.example}`
      : result.source.kind === "recording" ? "Annotated CSV" : "Single-beat CSV",
  };
}

export function History({ rows, study, clear, goToWorkspace }: {
  rows: Entry[]; study: Study; clear: () => void; goToWorkspace: () => void;
}) {
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const filtered = flaggedOnly ? rows.filter((row) => row.flags > 0) : rows;
  if (!rows.length) return <div className="panel empty-state">
    <span className="feature-icon"><HistoryIcon size={23} /></span>
    <h2>No analyses in this session</h2><p>Inspect a sample or import a signal to start a review history.</p>
    <Button onClick={goToWorkspace}>Open workspace</Button>
  </div>;
  return <section className="panel history-panel">
    <div className="panel-header">
      <div className="panel-heading"><span className="feature-icon"><HistoryIcon size={20} /></span>
        <div><h2>Analysis history</h2><p>{whole(rows.length)} results · Cleared when the page closes or reloads</p></div>
      </div>
      <Button size="small" onClick={clear}><Trash2 size={15} /> Clear history</Button>
    </div>
    <label className="checkbox-row"><input type="checkbox" checked={flaggedOnly}
      onChange={(event) => setFlaggedOnly(event.target.checked)} /> Only above-threshold results</label>
    {filtered.length === 0 ? <p className="history-empty">No results above threshold in this session.</p>
      : <div className="table-scroll" tabIndex={0} role="region" aria-label="Analysis history table">
        <table><thead><tr><th>Source</th><th>Model</th><th>Result</th><th>Time</th></tr></thead>
          <tbody>{filtered.map((row) => <tr key={row.id}><th>{row.source}</th><td>{study.models[row.model].name}</td>
            <td><span className={row.flags > 0 ? "history-flag" : "history-reference"}>{row.flags} / {row.count} flagged</span></td>
            <td><time dateTime={row.at.toISOString()}>{row.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time></td></tr>)}</tbody>
        </table>
      </div>}
  </section>;
}
