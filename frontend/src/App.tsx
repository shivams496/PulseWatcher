import {
  Activity, ArrowUpRight, AudioWaveform, ChartNoAxesCombined, ChevronRight,
  CircleAlert, Download, FileText, FileUp, FlaskConical, GitFork, History,
  LayoutGrid, Moon, PanelLeftClose, PanelLeftOpen, ScanLine, Sun,
} from "lucide-react";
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
  | { type: "upload"; upload: Upload; model: ModelKey };

const REPO = "https://github.com/shivams496/PulseWatcher";
const NAV = [
  { id: "overview", label: "Overview", icon: LayoutGrid },
  { id: "analysis", label: "ECG analysis", icon: Activity },
  { id: "simulation", label: "Live simulation", icon: AudioWaveform },
  { id: "explainability", label: "Explainability", icon: ScanLine },
  { id: "evaluation", label: "Model evaluation", icon: ChartNoAxesCombined },
  { id: "history", label: "Session history", icon: History },
  { id: "reports", label: "Reports", icon: FileText },
] as const;
type Page = typeof NAV[number]["id"];

const COPY: Record<Page, { title: string; desc: string }> = {
  overview: { title: "ECG research workstation", desc: "Review an ECG beat, its model reconstruction, and the evidence behind the assessment." },
  analysis: { title: "ECG analysis", desc: "Examine individual beats and compare the observed signal with its reconstruction." },
  simulation: { title: "Live simulation", desc: "Play back the selected beat from the current analysis in sample order." },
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
  const [collapsed, setCollapsed] = useState(false);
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
  const hasTrace = page === "overview" || page === "analysis" || page === "simulation" || page === "explainability";
  const analysisLoading = waiting || (!current && !analysisError);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("pulsewatcher-workstation-theme", theme); } catch { /* Theme stays in memory. */ }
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

  function storeResult(result: Analysis, upload: Upload | null) {
    const entry = { id: ++sequence.current, at: new Date(), source: sourceLabel(result), result, upload };
    setCurrent(entry);
    pickBeat(0);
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
      if (!controller.signal.aborted) storeResult(next, job.type === "upload" ? job.upload : null);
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
      ? { type: "upload", model: key, upload: source.upload }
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

  const title = NAV.find((item) => item.id === page)?.label;
  return (
    <div className={`app-shell ${collapsed ? "sidebar-collapsed" : ""}`}>
      <a className="skip-link" href="#main-content" onClick={(event) => {
        event.preventDefault(); document.getElementById("main-content")?.focus();
      }}>Skip to main content</a>
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="PulseWatcher overview" onClick={() => goTo("overview")}>
          <img src="/mark.svg" width={40} height={40} alt="" />
          <span><strong>PulseWatcher</strong><small>BIOMEDICAL RESEARCH</small></span>
        </a>
        <nav aria-label="Main navigation">
          {NAV.map(({ id, label, icon: Icon }) => <a key={id} href={`#${id}`}
            title={collapsed ? label : undefined} aria-label={label} aria-current={id === page ? "page" : undefined}
            onClick={() => goTo(id)}>
            <Icon size={17} strokeWidth={1.75} /><span>{label}</span>
          </a>)}
        </nav>
        <div className="sidebar-foot">
          {study && <div className="release-card" title={`Research release ${study.version}`}>
            <FlaskConical size={17} /><div><strong>Research release</strong><small>{study.version}</small></div>
          </div>}
          <a href={REPO} target="_blank" rel="noreferrer" title="Source repository" aria-label="Source repository">
            <GitFork size={16} /><span>Source repository</span><ArrowUpRight size={13} />
          </a>
        </div>
      </aside>
      <div className="app-body">
        <header className="topbar">
          <div className="breadcrumb">
            <Button className="collapse-button" variant="ghost" size="icon" onClick={() => setCollapsed(!collapsed)}
              aria-expanded={!collapsed} aria-label={collapsed ? "Expand navigation" : "Collapse navigation"}>
              {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
            </Button>
            <img src="/mark.svg" alt="" width="26" height="26" />
            <span>Workstation</span><ChevronRight size={14} /><strong>{title}</strong>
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
            {hasTrace && study && <div className="page-actions">
              <Button onClick={() => void exportReport()} disabled={!current || analysisLoading || !!analysisError || reporting} aria-busy={reporting}>
                <Download size={16} /> {reporting ? "Preparing PDF…" : "Export PDF"}
              </Button>
              <Button ref={uploadButton} variant="outline" className="upload-action" onClick={openUpload} disabled={analysisLoading || reporting}>
                <FileUp size={16} /> Upload ECG
              </Button>
            </div>}
          </div>
          {page === "overview" && <section className="cardiac-hero" aria-labelledby="cardiac-hero-title">
            <div className="cardiac-hero-copy">
              <p className="cardiac-hero-kicker">Cardiac signal research</p>
              <h2 id="cardiac-hero-title">See the signal.<br /><span>Study the rhythm.</span></h2>
              <p>Explore real ECG research examples, compare model reconstructions and investigate the evidence behind each assessment.</p>
              <div className="cardiac-hero-actions">
                <Button onClick={() => goTo("analysis")}>Explore ECG analysis</Button>
                <Button variant="outline" onClick={() => goTo("evaluation")}>Model evaluation</Button>
              </div>
            </div>
            <img className="cardiac-hero-art" src="/cardiac-hero.webp" alt="" width={1400} height={788} />
          </section>}
          {hasTrace && <div className="research-notice"><FlaskConical size={16} /><strong>Research only</strong><span>Model outputs describe reconstruction error, not clinical diagnoses.</span></div>}
          {reportError && <p className="inline-error" role="alert">{reportError}</p>}
          {studyError && <div className="panel empty-state" role="alert">
            <span className="feature-icon"><CircleAlert size={23} /></span><h2>Research service unavailable</h2>
            <p>{studyError}</p>
            <Button onClick={() => { setStudyError(""); setRevision((number) => number + 1); }}>Retry connection</Button>
          </div>}
          {!study && !studyError && <div className="workspace-grid" role="status" aria-label="Loading research workspace">
            <div className="panel skeleton scope-skeleton" /><div className="panel skeleton summary-skeleton" />
          </div>}
          {study && hasTrace && <Workspace key={page} mode={page} activeId={current?.id} result={current?.result ?? null}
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
            <span>PulseWatcher · ECG morphology research</span>
            <span>Research and education only</span>
            <span>
              <a
                href="https://sitepatent.com/?utm_source=shivams496-pulsewatcher.hf.space&utm_medium=badge"
                target="_blank"
                rel="nofollow noopener noreferrer"
              >
                <img
                  src="https://sitepatent.com/api/badge?style=dark"
                  alt="A SitePatent featured tool"
                  height="54"
                  style={{ height: 54, width: "auto" }}
                />
              </a>
              {" (publication pending)"}
            </span>
          </footer>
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
