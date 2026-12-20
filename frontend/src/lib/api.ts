export type ModelKey = "lstm" | "cnn" | "pca" | "patch";
export type Group = "reference" | "other";
export type Point = [number, number];
export type Metrics = {
  threshold: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  fpr: number;
  fnr: number;
  matrix: [[number, number], [number, number]];
};
export type Scores = Metrics & { ap: number; auc: number };
export type ModelResult = {
  name: string;
  test: Scores;
  intervals: Record<"ap" | "auc" | "recall" | "specificity" | "f1", [number, number]>;
  curves: { roc: Point[]; pr: Point[] };
  by_symbol: { symbol: string; group: string; count: number; flagged: number; rate: number }[];
  seeds: { seed: number; fitted_beats: number; validation: Scores; test: Scores; sweep: (Metrics & { percentile: number })[] }[];
  external?: Scores;
  performance: Record<string, number>;
};
export type Study = {
  version: string;
  default: ModelKey;
  validation_candidate: ModelKey;
  test_size: number;
  test_positive: number;
  external_size: number | null;
  external_positive: number | null;
  patients: Record<"train" | "validation" | "test", number>;
  splits: Record<"train" | "validation" | "test", { beats: number; records: number }>;
  artifacts: Record<ModelKey, { threshold: number; seed: number; bytes: number }>;
  models: Record<ModelKey, ModelResult>;
  threshold_percentile: number;
  reference_distribution: Record<ModelKey, { edges: number[]; counts: number[] }>;
  demo: Record<Group, number>;
};

export type Beat = {
  input: number[];
  reconstruction: number[];
  residual: number[];
  mse: number;
  percentile: number;
  flagged: boolean;
  position: number;
};
export type Analysis = {
  version: string;
  model: ModelKey;
  threshold: number;
  source: {
    kind: "demo" | "beat" | "recording";
    samples: number;
    omitted: number;
    rate: number | null;
    record?: string;
    annotation?: string;
    example?: number;
    population?: Group;
  };
  timing: {
    rr_ms: number[];
    median_rr_ms: number | null;
    median_bpm: number | null;
    duration_s: number;
    input_rate: number;
    model_rate: number;
    marked_peaks: number;
  } | null;
  beats: Beat[];
  flagged_count: number;
};
export type Upload = { file: File; rate?: number };

export async function checked(response: Response) {
  if (response.ok) return response;
  const payload: unknown = await response.json().catch(() => null);
  const detail = typeof payload === "object" && payload !== null && "detail" in payload ? payload.detail : null;
  throw new Error(typeof detail === "string" ? detail : "The research service could not complete the request.");
}

export async function getStudy(signal: AbortSignal): Promise<Study> {
  return (await checked(await fetch("/api/study", { signal }))).json();
}

export function exampleURL(group: Group, index: number, model: ModelKey, report = false) {
  return `/api/examples/${group}/${index}?model=${model}${report ? "&report=true" : ""}`;
}

export async function getExample(group: Group, index: number, model: ModelKey, signal: AbortSignal): Promise<Analysis> {
  return (await checked(await fetch(exampleURL(group, index, model), { signal }))).json();
}

function uploadURL(model: ModelKey, rate?: number, report?: number) {
  const query = new URLSearchParams({ model });
  if (rate !== undefined) query.set("rate", String(rate));
  if (report !== undefined) query.set("report", String(report));
  return `/api/analyze?${query}`;
}

export function analyzeFile(upload: Upload, model: ModelKey, progress: (pct: number) => void, signal: AbortSignal) {
  return new Promise<Analysis>((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    signal.addEventListener("abort", abort, { once: true });
    xhr.open("POST", uploadURL(model, upload.rate));
    xhr.setRequestHeader("Content-Type", "text/csv");
    xhr.responseType = "json";
    xhr.timeout = 45000;
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) progress(Math.min(99, Math.round(event.loaded * 100 / event.total)));
    };
    xhr.upload.onload = () => progress(100);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) resolve(xhr.response as Analysis);
      else reject(new Error(xhr.response?.detail ?? "The ECG could not be analyzed."));
    };
    xhr.onerror = () => reject(new Error("Connection interrupted. Retry the upload."));
    xhr.ontimeout = () => reject(new Error("The analysis timed out. Retry with a shorter file."));
    xhr.onabort = () => reject(new DOMException("Upload canceled", "AbortError"));
    xhr.onloadend = () => signal.removeEventListener("abort", abort);
    xhr.send(upload.file);
  });
}

export async function downloadReport(result: Analysis, index: number, upload: Upload | null) {
  const source = result.source;
  const response = source.kind === "demo"
    ? await fetch(exampleURL(source.population!, source.example! - 1, result.model, true))
    : await fetch(uploadURL(result.model, upload?.rate, index), {
      method: "POST", headers: { "Content-Type": "text/csv" }, body: upload?.file,
    });
  const url = URL.createObjectURL(await (await checked(response)).blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = "pulsewatcher-research.pdf";
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
