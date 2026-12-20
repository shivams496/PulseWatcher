import { FileCheck2, FileUp, UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import type { FormEvent } from "react";
import type { Upload } from "../lib/api";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "./ui/dialog";

const LIMIT = 2 * 1024 * 1024;

type Props = {
  onClose: () => void;
  onAnalyze: (upload: Upload, progress: (value: number) => void, signal: AbortSignal) => Promise<void>;
  returnFocus: () => void;
};

export function UploadDialog({ onClose, onAnalyze, returnFocus }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<"beat" | "recording">("beat");
  const [rate, setRate] = useState("");
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const request = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const busy = progress !== null;

  function close() {
    request.current?.abort();
    onClose();
  }

  function select(selected?: File) {
    setError("");
    if (!selected) return;
    if (!selected.name.toLowerCase().endsWith(".csv") || selected.size === 0 || selected.size > LIMIT) {
      setError("Choose a non-empty .csv file of 2 MiB or less.");
      setFile(null);
      return;
    }
    setFile(selected);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setError("");
    setProgress(0);
    try {
      await onAnalyze({ file, rate: mode === "recording" ? Number(rate) : undefined }, setProgress, controller.signal);
      if (!controller.signal.aborted) onClose();
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "Upload failed.");
    } finally {
      request.current = null;
      if (!controller.signal.aborted) setProgress(null);
    }
  }

  return (
    <Dialog open onOpenChange={(open) => { if (!open) close(); }}>
      <DialogContent onCloseAutoFocus={(event) => { event.preventDefault(); returnFocus(); }}>
        <span className="feature-icon"><FileUp size={21} /></span>
        <DialogTitle className="dialog-title">Import an ECG signal</DialogTitle>
        <DialogDescription className="dialog-description">
          Use a de-identified research CSV. The server processes it in memory. Switching or comparing models and exporting a PDF resends the CSV to this server.
        </DialogDescription>
        <form className="upload-form" onSubmit={submit}>
          <label className="field">Signal type
            <select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)} disabled={busy}>
              <option value="beat">One centered beat</option>
              <option value="recording">Recording with reviewed R peaks</option>
            </select>
          </label>
          <p className="field-help">
            {mode === "beat"
              ? <>One numeric column, optionally headed <code>ecg</code>. Use a single, centered beat with 10–4,096 samples.</>
              : <>Use the header <code>ecg,peak</code>. Mark reviewed R peaks with <code>1</code> and other samples with <code>0</code>.</>}
          </p>
          {mode === "recording" && <label className="field">Sample rate (Hz)
            <input type="number" min={100} max={1000} required value={rate}
              onChange={(event) => setRate(event.target.value)} disabled={busy} placeholder="100–1,000" />
          </label>}
          <input ref={input} type="file" accept=".csv,text/csv" hidden
            onChange={(event) => { select(event.target.files?.[0]); event.target.value = ""; }} />
          <button type="button" className={`dropzone ${dragging ? "dropzone-active" : ""}`}
            onClick={() => input.current?.click()} disabled={busy}
            onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (busy) return;
              if (event.dataTransfer.files.length !== 1) {
                setError("Choose one CSV file.");
                return;
              }
              select(event.dataTransfer.files[0]);
            }}>
            {file ? <FileCheck2 size={24} /> : <UploadCloud size={24} />}
            <strong>{file ? file.name : "Choose or drop your CSV"}</strong>
            <span>{file ? `${(file.size / 1024).toFixed(1)} KB · Click to replace` : "UTF-8 CSV · Up to 2 MiB"}</span>
          </button>
          {progress !== null && <div className="upload-progress" role="status">
            <span>{progress === 100 ? "Analyzing signal…" : `Uploading… ${progress}%`}</span>
            <progress aria-label="Upload progress" max={100} value={progress === 100 ? undefined : progress} />
          </div>}
          {error && <p className="inline-error" role="alert">{error}</p>}
          <div className="dialog-actions">
            <Button type="button" onClick={close}>{busy ? "Cancel upload" : "Cancel"}</Button>
            <Button variant="primary" type="submit" disabled={!file || busy}>Analyze signal</Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
