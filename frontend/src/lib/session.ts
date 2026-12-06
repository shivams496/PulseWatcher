import type { Analysis, Upload } from "./api";

export type Entry = {
  id: number;
  at: Date;
  source: string;
  result: Analysis;
  upload: Upload | null;
};

export function sourceLabel(result: Analysis) {
  const { source } = result;
  if (source.kind === "demo") return `MIT-BIH ${source.record} · Sample ${source.example}`;
  return source.kind === "recording" ? "Annotated CSV" : "Single-beat CSV";
}

export function addEntry(entries: Entry[], next: Entry) {
  // Keep uploaded recordings available for inspection and PDF export in this tab.
  let beats = 0;
  let bytes = 0;
  const retained = [next, ...entries].slice(0, 60);
  for (const [index, entry] of retained.entries()) {
    beats += entry.result.beats.length;
    bytes += entry.upload?.file.size ?? 0;
    if (beats > 800 || bytes > 12 * 1024 * 1024) return retained.slice(0, index);
  }
  return retained;
}

export const sessionTime = new Intl.DateTimeFormat(undefined, {
  dateStyle: "short", timeStyle: "medium",
});
