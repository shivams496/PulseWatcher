import {
  Activity, ArrowUpRight, ChevronRight, CircleAlert, Download, FileUp, FlaskConical,
  GitFork, History as HistoryIcon, LayoutPanelTop, Moon, Sun,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Evaluation } from "./components/Evaluation";
import { entry, History } from "./components/History";
import type { Entry } from "./components/History";
import { UploadDialog } from "./components/UploadDialog";
import { Workspace } from "./components/Workspace";
import { Button } from "./components/ui/button";
import { analyzeFile, downloadReport, getExample, getStudy } from "./lib/api";
import type { Analysis, Group, ModelKey, Study, Upload } from "./lib/api";

type Page = "workspace" | "evaluation" | "history";
type Job = { type: "demo"; group: Group; index: number; model: ModelKey } | { type: "upload"; upload: Upload; model: ModelKey };

const REPO = "https://github.com/shivams496/PulseWatcher";
const NAV = [
  { id: "workspace", label: "Signal workspace", icon: LayoutPanelTop },
  { id: "evaluation", label: "Model evaluation", icon: Activity },
  { id: "history", label: "Session history", icon: HistoryIcon },
] as const;

const COPY = {
  workspace: { title: "Signal workspace", desc: "Inspect ECG beats, compare reconstructions and review model flags." },
  evaluation: { title: "Model evaluation", desc: "Compare reconstruction models on an independent, held-out patient cohort." },
  history: { title: "Session history", desc: "Review the model results generated in this session." },
};

function currentPage(): Page {
  const hash = window.location.hash.slice(1);
  return hash === "evaluation" || hash === "history" ? hash : "workspace";
}

function initialTheme() {
  try { return localStorage.getItem("pulsewatcher-theme") === "dark" ? "dark" : "light"; }
  catch { return "light"; }
}

export default function App() {
  const [theme, setTheme] = useState(initialTheme);
  const [page, setPage] = useState(currentPage);
  const [study, setStudy] = useState<Study | null>(null);
  const [studyError, setStudyError] = useState("");
  const [revision, setRevision] = useState(0);
  const [job, setJob] = useState<Job | null>(null);
  const [group, setGroup] = useState<Group>("reference");
  const [index, setIndex] = useState(0);
  const [beatIndex, pickBeat] = useState(0);
  const [result, setResult] = useState<Analysis | null>(null);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [reportError, setReportError] = useState("");
  const [reporting, setReporting] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [rows, setRows] = useState<Entry[]>([]);
  const uploadOrigin = useRef<HTMLElement | null>(null);
  const uploadButton = useRef<HTMLButtonElement>(null);
  const model = job?.model ?? study?.default;
  const active = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("pulsewatcher-theme", theme); } catch { /* Theme stays in memory. */ }
  }, [theme]);

  useEffect(() => {
    function onHash() { setPage(currentPage()); }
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

  function storeResult(next: Analysis, input: Upload | null) {
    setResult(next);
    setUpload(input);
    pickBeat(0);
    setAnalysisError("");
    setReportError("");
    const row = entry(next);
    setRows((previous) => [row, ...previous].slice(0, 60));
  }

  useEffect(() => {
    if (!job) return;
    const controller = new AbortController();
    active.current = controller;
    setWaiting(true);
    setAnalysisError("");
    setReportError("");
    const response = job.type === "demo"
      ? getExample(job.group, job.index, job.model, controller.signal)
      : analyzeFile(job.upload, job.model, () => {}, controller.signal);
    response.then((next) => {
      if (!controller.signal.aborted) storeResult(next, job.type === "upload" ? job.upload : null);
    }).catch((cause: unknown) => {
      if (!controller.signal.aborted) setAnalysisError(cause instanceof Error ? cause.message : "Analysis failed.");
    }).finally(() => {
      if (!controller.signal.aborted) setWaiting(false);
    });
    return () => controller.abort();
  }, [job]);

  function pickExample(nextGroup: Group, nextIndex: number) {
    if (!model) return;
    setGroup(nextGroup);
    setIndex(nextIndex);
    setUpload(null);
    setJob({ type: "demo", model, group: nextGroup, index: nextIndex });
  }

  function changeModel(key: ModelKey) {
    if (key === model) return;
    setJob(upload && result?.source.kind !== "demo"
      ? { type: "upload", model: key, upload }
      : { type: "demo", model: key, group, index });
  }

  async function importFile(file: Upload, progress: (value: number) => void, signal: AbortSignal) {
    if (!model) return;
    const next = await analyzeFile(file, model, progress, signal);
    if (signal.aborted) return;
    active.current?.abort();
    setWaiting(false);
    storeResult(next, file);
    // Keep the current model in the existing job. The imported file is already scored.
    goTo("workspace");
  }

  function goTo(next: Page) {
    setPage(next);
    window.location.hash = next;
  }

  function openUpload() {
    uploadOrigin.current = document.activeElement instanceof HTMLElement ? document.activeElement : uploadButton.current;
    setUploadOpen(true);
  }

  async function exportReport() {
    if (!result || waiting || reporting) return;
    setReporting(true);
    setReportError("");
    try { await downloadReport(result, beatIndex, upload); }
    catch (cause) { setReportError(cause instanceof Error ? cause.message : "The PDF could not be generated."); }
    finally { setReporting(false); }
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault(); document.getElementById("main-content")?.focus();
      }}>Skip to main content</a>
      <aside className="sidebar">
        <a className="brand" href="#workspace" onClick={() => setPage("workspace")}>
          <img src="/mark.svg" width={40} height={40} alt="" />
          <span><strong>PulseWatcher</strong><small>ECG research</small></span>
        </a>
        <nav aria-label="Main navigation">
          {NAV.map(({ id, label, icon: Icon }) => <a key={id} href={`#${id}`}
            aria-current={id === page ? "page" : undefined} onClick={() => setPage(id)}>
            <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
          </a>)}
        </nav>
        <div className="sidebar-foot">
          <div className="release-card">
            <FlaskConical size={17} /><div><strong>Research release</strong>
              <small>{study?.version ?? "Loading release"}</small></div>
          </div>
          <a href={REPO} target="_blank" rel="noreferrer"><GitFork size={16} /> Source repository <ArrowUpRight size={13} /></a>
        </div>
      </aside>
      <div className="app-body">
        <header className="topbar">
          <div className="breadcrumb"><img src="/mark.svg" alt="" width="26" height="26" />
            <span>Research lab</span><ChevronRight size={14} /><strong>{NAV.find((item) => item.id === page)?.label}</strong>
          </div>
          <div className="toolbar">
            {study && model && <label className="model-field"><span>Model</span>
              <select aria-label="Analysis model" value={model} onChange={(event) => changeModel(event.target.value as ModelKey)}
                disabled={uploadOpen || reporting}>
                {Object.entries(study.models).map(([key, value]) => <option key={key} value={key}>{value.name}</option>)}
              </select>
            </label>}
            <Button variant="ghost" size="icon" onClick={() => setTheme(theme === "light" ? "dark" : "light")}
              aria-label={theme === "light" ? "Use dark theme" : "Use light theme"}>
              {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
            </Button>
          </div>
        </header>
        <main id="main-content" tabIndex={-1}>
          <div className="page-heading">
            <div><h1>{COPY[page].title}</h1><p>{COPY[page].desc}</p></div>
            {page === "workspace" && study && <div className="page-actions">
              <Button onClick={exportReport} disabled={!result || waiting || !!analysisError || reporting} aria-busy={reporting}>
                <Download size={17} /> {reporting ? "Preparing PDF…" : "Export PDF"}
              </Button>
              <Button ref={uploadButton} variant="primary" onClick={openUpload} disabled={waiting || reporting}>
                <FileUp size={17} /> Upload ECG
              </Button>
            </div>}
          </div>
          {reportError && page === "workspace" && <p className="inline-error" role="alert">{reportError}</p>}
          {studyError && <div className="panel empty-state" role="alert">
            <span className="feature-icon"><CircleAlert size={23} /></span><h2>Research service unavailable</h2>
            <p>{studyError}</p>
            <Button onClick={() => { setStudyError(""); setRevision((number) => number + 1); }}>Retry connection</Button>
          </div>}
          {!study && !studyError && <div className="workspace-grid" aria-busy="true" aria-label="Loading research workspace">
            <div className="panel skeleton scope-skeleton" /><div className="panel skeleton summary-skeleton" />
          </div>}
          {study && page === "workspace" && <Workspace result={result} study={study} group={group} index={index}
            beatIndex={beatIndex} loading={waiting || (!result && !analysisError)} error={analysisError}
            pickExample={pickExample} pickBeat={pickBeat} retry={() => { if (job) setJob({ ...job }); }} />}
          {study && model && page === "evaluation" && <Evaluation key={model} study={study} model={model} />}
          {study && page === "history" && <History rows={rows} study={study} clear={() => setRows([])}
            goToWorkspace={() => goTo("workspace")} />}
          <footer><span>PulseWatcher · ECG morphology research</span><span>Research and education only</span></footer>
        </main>
      </div>
      {uploadOpen && <UploadDialog onAnalyze={importFile} onClose={() => setUploadOpen(false)}
        returnFocus={() => {
          if (uploadOrigin.current?.isConnected) uploadOrigin.current.focus();
          else uploadButton.current?.focus();
        }} />}
    </div>
  );
}
