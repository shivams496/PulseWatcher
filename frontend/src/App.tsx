import { CircleAlert, ArrowUpRight, Download, FileUp, Moon, Sun, Menu, X } from "lucide-react";
import { Overview } from "./components/Overview";
import { useEffect, useRef, useState } from "react";
import { Evaluation } from "./components/Evaluation";
import { SessionHistory } from "./components/History";
import { Reports } from "./components/Reports";
import { UploadDialog } from "./components/UploadDialog";
import { Workspace } from "./components/Workspace";
import { Button } from "./components/ui/button";
import { analyzeFile, downloadReport, getExample, getStudy } from "./lib/api";
import type { Analysis, Group, ModelKey, Study, Upload } from "./lib/api";
import { addEntry, sourceLabel } from "./lib/session";
import type { Entry } from "./lib/session";

type Job = { type: "demo"; group: Group; index: number; model: ModelKey }
  | { type: "upload"; upload: Upload; beat: number; model: ModelKey };

const REPO = "https://github.com/shivams496/PulseWatcher";
const NAV = [
  { id: "overview", label: "Overview", short: "Overview" },
  { id: "analysis", label: "ECG analysis", short: "Analysis" },
  { id: "simulation", label: "Playback", short: "Playback" },
  { id: "compare", label: "Compare models", short: "Compare" },
  { id: "explainability", label: "Explain residuals", short: "Explain" },
  { id: "evaluation", label: "Model evaluation", short: "Evaluation" },
  { id: "history", label: "Session history", short: "History" },
  { id: "reports", label: "Reports", short: "Reports" },
] as const;
type Page = typeof NAV[number]["id"];

const COPY: Record<Page, { title: string; desc: string }> = {
  overview: { title: "ECG research workstation", desc: "Review an ECG beat, its model reconstruction, and the evidence behind the assessment." },
  compare: { title: "Compare models", desc: "Inspect the same beat at the same scale. Each model uses its own validation threshold." },
  analysis: { title: "ECG analysis", desc: "Examine individual beats and compare the observed signal with its reconstruction." },
  simulation: { title: "Beat playback", desc: "Replay an analyzed beat. The assessment appears when playback finishes." },
  explainability: { title: "Explainability", desc: "Locate the samples contributing most to the reconstruction error." },
  evaluation: { title: "Model evaluation", desc: "Compare the reconstruction models on held-out subjects." },
  history: { title: "Session history", desc: "Find previous assessments and reopen a beat for inspection." },
  reports: { title: "Research reports", desc: "Review the selected beat and export its analysis as a vector PDF." },
};

function currentPage(): Page {
  const hash = window.location.hash.slice(1);
  if (hash === "workspace") return "analysis";
  return NAV.find((item) => item.id === hash)?.id ?? "overview";
}

function initialTheme() {
  try { return localStorage.getItem("pulsewatcher-workstation-theme") === "light" ? "light" : "dark"; }
  catch { return "dark"; }
}

export default function App() {
  const [theme, setTheme] = useState(initialTheme);
  const [page, setPage] = useState(currentPage);
  const [menu, setMenu] = useState(false);
  const [study, setStudy] = useState<Study | null>(null);
  const [studyError, setStudyError] = useState("");
  const [revision, setRevision] = useState(0);
  const [job, setJob] = useState<Job | null>(null);
  const [requestedModel, setRequestedModel] = useState<ModelKey | null>(null);
  const [group, setGroup] = useState<Group>("reference");
  const [index, setIndex] = useState(0);
  const [beatIndex, pickBeat] = useState(0);
  const [current, setCurrent] = useState<Entry | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [reportError, setReportError] = useState("");
  const [reporting, setReporting] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [rows, setRows] = useState<Entry[]>([]);
  const uploadOrigin = useRef<HTMLElement | null>(null);
  const uploadButton = useRef<HTMLButtonElement>(null);
  const active = useRef<AbortController | null>(null);
  const sequence = useRef(0);
  const model = requestedModel ?? study?.default;
  const hasTrace = page === "compare" || page === "overview" || page === "analysis" || page === "simulation" || page === "explainability";
  const analysisLoading = waiting || (!current && !analysisError);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content",
      getComputedStyle(document.documentElement).getPropertyValue("--background").trim());
    try { localStorage.setItem("pulsewatcher-workstation-theme", theme); } catch { /* Theme stays in memory. */ }
  }, [theme]);

  useEffect(() => {
    function onHash() { setMenu(false); setPage(currentPage()); window.scrollTo(0, 0); }
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getStudy(controller.signal).then((catalog) => {
      if (controller.signal.aborted) return;
      setStudy(catalog);
      setJob({ type: "demo", group: "reference", index: 0, model: catalog.default });
    }).catch((cause: unknown) => {
      if (!controller.signal.aborted) setStudyError(cause instanceof Error ? cause.message : "The study catalog is unavailable.");
    });
    return () => controller.abort();
  }, [revision]);

  function storeResult(result: Analysis, upload: Upload | null, selected = 0) {
    const entry = { id: ++sequence.current, at: new Date(), source: sourceLabel(result), result, upload };
    setCurrent(entry);
    pickBeat(Math.min(selected, result.beats.length - 1));
    setRows((previous) => addEntry(previous, entry));
  }

  useEffect(() => {
    if (!job) return;
    const controller = new AbortController();
    active.current = controller;
    const response = job.type === "demo"
      ? getExample(job.group, job.index, job.model, controller.signal)
      : analyzeFile(job.upload, job.model, () => {}, controller.signal);
    response.then((next) => {
      if (!controller.signal.aborted) storeResult(next, job.type === "upload" ? job.upload : null, job.type === "upload" ? job.beat : 0);
    }).catch((cause: unknown) => {
      if (!controller.signal.aborted) setAnalysisError(cause instanceof Error ? cause.message : "Analysis failed.");
    }).finally(() => {
      if (!controller.signal.aborted) setWaiting(false);
    });
    return () => controller.abort();
  }, [job]);

  function requestAnalysis(nextJob: Job) {
    active.current?.abort();
    setWaiting(true);
    setAnalysisError("");
    setReportError("");
    setJob(nextJob);
  }

  function pickExample(nextGroup: Group, nextIndex: number) {
    if (!model) return;
    setGroup(nextGroup);
    setIndex(nextIndex);
    requestAnalysis({ type: "demo", model, group: nextGroup, index: nextIndex });
  }

  function changeModel(key: ModelKey) {
    if (key === model) return;
    setRequestedModel(key);
    const source = waiting ? job : current?.upload ? { type: "upload" as const, upload: current.upload } : null;
    requestAnalysis(source?.type === "upload"
      ? { type: "upload", model: key, upload: source.upload, beat: beatIndex }
      : { type: "demo", model: key, group, index });
  }

  async function importFile(upload: Upload, progress: (value: number) => void, signal: AbortSignal) {
    if (!model) return;
    const next = await analyzeFile(upload, model, progress, signal);
    if (signal.aborted) return;
    active.current?.abort();
    setJob(null);
    setWaiting(false);
    setAnalysisError("");
    setReportError("");
    storeResult(next, upload);
    goTo("analysis");
  }

  function goTo(next: Page) {
    setMenu(false);
    setPage(next);
    window.location.hash = next;
    window.scrollTo(0, 0);
  }

  function openEntry(entry: Entry, nextPage: "analysis" | "reports") {
    active.current?.abort();
    setJob(null);
    setWaiting(false);
    setAnalysisError("");
    setReportError("");
    setRequestedModel(entry.result.model);
    setCurrent(entry);
    pickBeat(0);
    const source = entry.result.source;
    if (source.population !== undefined && source.example !== undefined) {
      setGroup(source.population);
      setIndex(source.example - 1);
    }
    goTo(nextPage);
  }

  function openUpload() {
    uploadOrigin.current = document.activeElement instanceof HTMLElement ? document.activeElement : uploadButton.current;
    setUploadOpen(true);
  }

  async function exportReport(entry = current, beat = beatIndex) {
    if (!entry || reporting) return;
    setReporting(true);
    setReportError("");
    try { await downloadReport(entry.result, beat, entry.upload); }
    catch (cause) { setReportError(cause instanceof Error ? cause.message : "The PDF could not be generated."); }
    finally { setReporting(false); }
  }

  const activePage = NAV.find((item) => item.id === page)!;
  const modelSelect = study && model && <label className="model-field"><span>Model</span>
    <select aria-label="Analysis model" value={model} onChange={(event) => changeModel(event.target.value as ModelKey)}
      disabled={uploadOpen || reporting}>
      {Object.entries(study.models).map(([key, value]) => <option key={key} value={key}>{value.name}</option>)}
    </select>
  </label>;
  return (
    <div className="lab" data-page={page}>
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault(); document.getElementById("main-content")?.focus();
      }}>Skip to main content</a>
      <header className="mast" onKeyDown={event => {
        if (menu && event.key === "Escape") { setMenu(false); document.getElementById("menu-trigger")?.focus(); }
      }}>
        <a className="wordmark" href="#overview" onClick={() => goTo("overview")} aria-label="PulseWatcher overview">
          <img src="/mark.svg" alt="" width="37" height="37" />PulseWatcher
        </a>
        <button id="menu-trigger" className="menu-trigger" type="button" aria-expanded={menu}
          aria-label={menu ? "Close navigation" : "Open navigation"} aria-controls="sections" onClick={() => setMenu(!menu)}>
          {menu ? <X size={21}/> : <Menu size={21}/>}
        </button>
        <nav id="sections" aria-label="Main navigation" data-open={menu}>
          {NAV.map(({ id, label, short }) => <a key={id} href={`#${id}`}
            aria-label={label} aria-current={id === page ? "page" : undefined}
            onClick={() => goTo(id)}>{short}</a>)}
        </nav>
        <div className="mast-actions">
          <Button variant="ghost" size="icon" onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            aria-label={theme === "light" ? "Use dark theme" : "Use light theme"}>
            {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
          </Button>
          <Button ref={uploadButton} variant="outline" className="upload-action" aria-label="Upload ECG"
            onClick={() => { setMenu(false); openUpload(); }} disabled={!study || analysisLoading || reporting}>
            <FileUp size={16} /><span>Upload ECG</span>
          </Button>
        </div>
      </header>
      <main id="main-content" tabIndex={-1}>
        {page === "overview" ? <>
          <Overview result={current?.result} beatIndex={beatIndex} busy={analysisLoading || !!analysisError}
            openAnalysis={() => goTo("analysis")} openPlayback={() => goTo("simulation")} />
          <div className="bench-heading"><h2>Signal workspace</h2>{modelSelect}</div>
        </> : <div className="page-heading" key={`heading-${page}`}>
          <div><span className="eyebrow">PulseWatcher &nbsp; / &nbsp; {activePage.short}</span>
            <h1>{COPY[page].title}</h1><p>{COPY[page].desc}</p></div>
          <div className="page-actions">
            {page !== "history" && modelSelect}
            {hasTrace && study && <Button onClick={() => void exportReport()}
              disabled={!current || analysisLoading || !!analysisError || reporting} aria-busy={reporting}>
              <Download size={16} /> {reporting ? "Preparing PDF…" : "Export PDF"}
            </Button>}
          </div>
        </div>}
          {reportError && <p className="inline-error" role="alert">{reportError}</p>}
          {studyError && <div className="panel empty-state" role="alert">
            <span className="feature-icon"><CircleAlert size={23} /></span><h2>Research service unavailable</h2>
            <p>{studyError}</p>
            <Button onClick={() => { setStudyError(""); setRevision((number) => number + 1); }}>Retry connection</Button>
          </div>}
          {!study && !studyError && <div className="workspace-grid" role="status" aria-label="Loading research workspace">
            <div className="panel skeleton scope-skeleton" /><div className="panel skeleton summary-skeleton" />
          </div>}
          {study && hasTrace && <Workspace key={page} mode={page} upload={current?.upload ?? null} activeId={current?.id} result={current?.result ?? null}
            study={study} group={group} index={index} beatIndex={beatIndex}
            loading={analysisLoading} error={analysisError} pickExample={pickExample} pickBeat={pickBeat}
            retry={() => { if (job) requestAnalysis({ ...job }); }} />}
          {study && model && page === "evaluation" && <Evaluation key={model} study={study} model={model} />}
          {study && page === "history" && <SessionHistory rows={rows} study={study} clear={() => setRows([])}
            open={(entry) => openEntry(entry, "analysis")} report={(entry) => openEntry(entry, "reports")}
            goToWorkspace={() => goTo("analysis")} />}
          {study && page === "reports" && <Reports entry={current} rows={rows} study={study} beatIndex={beatIndex}
            pickBeat={pickBeat} open={(entry) => openEntry(entry, "reports")} loading={analysisLoading}
            reporting={reporting} error={analysisError} exportReport={() => void exportReport()} />}
        <footer>
          <span>Research and education only · Results describe waveform error, not a diagnosis.</span>
          <a href={REPO} target="_blank" rel="noreferrer">Source code <ArrowUpRight size={14}/></a>
        </footer>
      </main>
      {uploadOpen && <UploadDialog onAnalyze={importFile} onClose={() => setUploadOpen(false)}
        returnFocus={() => {
          if (uploadOrigin.current?.isConnected) uploadOrigin.current.focus();
          else uploadButton.current?.focus();
        }} />}
    </div>
  );
}
