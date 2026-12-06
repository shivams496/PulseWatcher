import { ArrowUpRight, FileText, History as HistoryIcon, Search, Trash2 } from "lucide-react";
import { useState } from "react";
import type { Study } from "../lib/api";
import { sessionTime } from "../lib/session";
import type { Entry } from "../lib/session";
import { mse, whole } from "../lib/utils";
import { Button } from "./ui/button";

export function SessionHistory({ rows, study, clear, open, report, goToWorkspace }: {
  rows: Entry[]; study: Study; clear: () => void; open: (entry: Entry) => void;
  report: (entry: Entry) => void; goToWorkspace: () => void;
}) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const search = query.trim().toLowerCase();
  const filtered = rows.filter(({ source, result, at }) => {
    const matches = `${source} ${study.models[result.model].name} ${sessionTime.format(at)}`
      .toLowerCase().includes(search);
    return matches && (filter === "all" || (filter === "flagged") === (result.flagged_count > 0));
  });

  if (rows.length === 0) return <div className="panel empty-state">
    <span className="feature-icon"><HistoryIcon size={23} /></span>
    <h2>No analyses in this session</h2><p>Inspect a sample or import a signal to start a review history.</p>
    <Button onClick={goToWorkspace}>Open ECG analysis</Button>
  </div>;

  return <section className="panel history-panel">
    <div className="panel-header">
      <div className="panel-heading"><span className="feature-icon"><HistoryIcon size={19} /></span>
        <div><h2>Analysis history</h2><p>{whole(rows.length)} retained runs · Stored in this tab</p></div>
      </div>
      <Button size="small" onClick={clear}><Trash2 size={15} /> Clear history</Button>
    </div>
    <div className="history-controls">
      <label className="history-search"><Search size={16} /><span className="sr-only">Search analyses</span>
        <input type="search" placeholder="Search samples or models" value={query}
          onChange={(event) => setQuery(event.target.value)} />
      </label>
      <label><span className="sr-only">Filter assessments</span>
        <select value={filter} onChange={(event) => setFilter(event.target.value)}>
          <option value="all">All assessments</option>
          <option value="flagged">Contains above-threshold beats</option>
          <option value="within">All beats within threshold</option>
        </select>
      </label>
      <span className="note">{filtered.length} of {rows.length} runs</span>
    </div>
    {filtered.length === 0 ? <p className="history-empty">No analyses match these filters.</p>
      : <div className="table-scroll" tabIndex={0} role="region" aria-label="Analysis history table">
        <table><thead><tr><th>Source and timestamp</th><th>Model</th><th>Assessment</th><th>Beat 1 MSE</th><th>Threshold</th><th>Actions</th></tr></thead>
          <tbody>{filtered.map((entry) => {
            const { id, at, source, result } = entry;
            return <tr key={id}>
              <th scope="row">{source}<time className="table-subline" dateTime={at.toISOString()}>{sessionTime.format(at)}</time></th>
              <td>{study.models[result.model].name}</td>
              <td><span className={result.flagged_count > 0 ? "history-flag" : "history-reference"}>
                {result.beats.length === 1
                  ? result.flagged_count ? "Above threshold" : "Within threshold"
                  : `${result.flagged_count} / ${result.beats.length} flagged`}
              </span></td>
              <td>{mse(result.beats[0]!.mse)}</td><td>{mse(result.threshold)}</td>
              <td><div className="row-actions">
                <Button size="small" onClick={() => open(entry)}><ArrowUpRight size={14} /> Inspect</Button>
                <Button size="icon" variant="ghost" title="Open report" aria-label={`Open report for ${source}`}
                  onClick={() => report(entry)}><FileText size={16} /></Button>
              </div></td>
            </tr>;
          })}</tbody>
        </table>
      </div>}
  </section>;
}
