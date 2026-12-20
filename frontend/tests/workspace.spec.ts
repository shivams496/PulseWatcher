import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

async function ready(page: Page) {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Beat reconstruction" })).toBeVisible();
}

async function navigate(page: Page, name: string) {
  const menu = page.getByRole("button", { name: "Open navigation" });
  if (await menu.isVisible()) await menu.click();
  await page.getByRole("navigation", { name: "Main navigation" }).getByRole("link", { name, exact: true }).click();
}

test("sample inspection, linked residuals, zoom and pan", async ({ page, request }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await ready(page);
  await expect(page.getByText("MIT-BIH 100 · Lead MLII · Normal beat (N) (dataset label)")).toBeVisible();
  const cursor = page.getByRole("slider", { name: "Inspect sample" });
  await cursor.focus();
  await page.keyboard.press("ArrowRight");
  await expect(cursor).toHaveValue("94");
  await page.getByRole("button", { name: "Zoom in around inspected sample" }).click();
  const first = Number(await cursor.getAttribute("min"));
  await page.getByRole("button", { name: "Pan right" }).click();
  expect(Number(await cursor.getAttribute("min"))).toBeGreaterThan(first);
  const trace = page.locator(".trace-pannable");
  const box = (await trace.boundingBox())!;
  const previous = Number(await cursor.getAttribute("min"));
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * .7, box.y + box.height / 2);
  await page.mouse.up();
  expect(Number(await cursor.getAttribute("min"))).toBeLessThan(previous);
  await page.getByRole("button", { name: "Reset viewport" }).click();
  await expect(cursor).toHaveAttribute("min", "0");
  await page.getByLabel("Reference annotation group").selectOption("other");
  await page.getByLabel("Sample number", { exact: true }).selectOption("99");
  const result = await (await request.get("/api/examples/other/99?model=lstm")).json();
  expect(result.beats[0].flagged).toBe(true);
  await expect(page.getByLabel("Beat assessment")).toContainText("Above threshold");
  await navigate(page, "Explain residuals");
  await expect(page.getByLabel("Reconstruction error heatmap")).toBeVisible();
  const residual: number[] = result.beats[0].residual;
  const largest = residual.indexOf(Math.max(...residual));
  await page.getByRole("button", { name: new RegExp(`Sample ${String(largest).padStart(3, "0")}`) }).click();
  await expect(cursor).toHaveValue(String(largest));
  await expect(page.locator(".scrub-values")).toContainText(residual[largest]!.toFixed(6));
  await expect(page.getByText(/account for .* of the total squared error/)).toBeVisible();
  expect(errors).toEqual([]);
});

test("simulation can pause, resume, finish, and reset without interim classifications", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await ready(page);
  await navigate(page, "Playback");
  await expect(page.getByText("Awaiting full beat")).toBeVisible();
  await page.clock.install();
  await page.getByLabel("Speed", { exact: true }).selectOption("0.1");
  const progress = page.getByRole("progressbar", { name: "Playback progress" });
  await page.getByRole("button", { name: "Start playback" }).click();
  await page.clock.runFor(560);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  const paused = Number(await progress.getAttribute("value"));
  expect(paused).toBeGreaterThan(1);
  expect(paused).toBeLessThan(187);
  await page.clock.runFor(400);
  await expect(progress).toHaveAttribute("value", String(paused));
  await expect(page.getByText("Awaiting full beat")).toBeVisible();
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await page.clock.runFor(6000);
  await expect(progress).toHaveAttribute("value", "187");
  await expect(page.getByLabel("Beat assessment")).toContainText("Within threshold");
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(progress).toHaveAttribute("value", "0");
  await expect(page.getByText("Awaiting full beat")).toBeVisible();
});

test("evaluation explores verified metrics and a fixed validation distribution", async ({ page, request }) => {
  await ready(page);
  await navigate(page, "Model evaluation");
  await expect(page.getByRole("heading", { name: "Model comparison" })).toBeVisible();
  await expect(page.getByText("Validation lead")).toBeVisible();
  await page.getByRole("button", { name: "ROC", exact: true }).click();
  await expect(page.getByLabel("Receiver operating characteristic curve")).toBeVisible();
  await page.getByLabel("Reference error percentile").selectOption("90");
  await expect(page.locator(".histogram-legend")).toContainText("Explorer");
  const study = await (await request.get("/api/study")).json();
  const distribution = study.reference_distribution.lstm;
  const inspect = page.getByRole("slider", { name: "Inspect bin" });
  await inspect.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.locator(".distribution output")).toContainText(`${new Intl.NumberFormat("en").format(distribution.counts[1])} beats`);
  await navigate(page, "ECG analysis");
  await expect(page.getByLabel("Beat assessment")).toContainText(study.artifacts.lstm.threshold.toFixed(6));
});

test("session filtering, prior result inspection, and PDF export", async ({ page }) => {
  await ready(page);
  await page.getByLabel("Reference annotation group").selectOption("other");
  await page.getByLabel("Sample number", { exact: true }).selectOption("99");
  await expect(page.getByLabel("Beat assessment")).toContainText("Above threshold");
  await navigate(page, "Session history");
  await page.getByRole("searchbox", { name: "Search analyses" }).fill("Sample 100");
  await page.getByLabel("Filter assessments").selectOption("flagged");
  const row = page.getByRole("row").filter({ hasText: "Sample 100" });
  await expect(row).toContainText("Above threshold");
  await row.getByRole("button", { name: "Inspect" }).click();
  await expect(page.getByLabel("Sample number", { exact: true })).toHaveValue("99");
  await expect(page.getByLabel("Beat assessment")).toContainText("Above threshold");
  await navigate(page, "Reports");
  await expect(page.getByRole("heading", { name: "Selected beat report" })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PDF" }).click();
  expect((await download).suggestedFilename()).toBe("pulsewatcher-research.pdf");
  await navigate(page, "Session history");
  await page.getByRole("button", { name: "Clear history" }).click();
  await expect(page.getByRole("heading", { name: "No analyses in this session" })).toBeVisible();
});

test("upload validation, keyboard dismissal, real beat upload and model change", async ({ page, request }) => {
  await ready(page);
  await page.getByRole("button", { name: "Upload ECG" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Upload ECG" })).toBeFocused();
  await page.getByRole("button", { name: "Upload ECG" }).click();
  const input = page.locator('input[type="file"]');
  await input.setInputFiles({ name: "invalid.csv", mimeType: "text/csv", buffer: Buffer.from("ecg\n12\n") });
  await page.getByRole("button", { name: "Analyze signal" }).click();
  await expect(page.getByRole("alert")).toContainText("at least 10");
  const result = await (await request.get("/api/examples/reference/0?model=lstm")).json();
  const csv = "ecg\n" + result.beats[0].input.join("\n");
  await input.setInputFiles({ name: "reference-ecg.csv", mimeType: "text/csv", buffer: Buffer.from(csv) });
  await page.getByRole("button", { name: "Analyze signal" }).click();
  await expect(page.getByText("Single-beat CSV · 187 input samples")).toBeVisible();
  await page.getByLabel("Analysis model").selectOption("pca");
  await expect(page.getByLabel("Beat assessment")).toContainText("PCA reconstruction");
  await expect(page.getByText("Single-beat CSV · 187 input samples")).toBeVisible();
});

test("annotated recording upload exposes beat navigation and RR timing", async ({ page, request }) => {
  await ready(page);
  const result = await (await request.get("/api/examples/reference/0?model=lstm")).json();
  const beat: number[] = result.beats[0].input;
  const rows = Array.from({ length: 1080 }, (_item, i) => {
    const offset = i % 360;
    return `${beat[offset] ?? 0},${offset === 93 ? 1 : 0}`;
  });
  await page.getByRole("button", { name: "Upload ECG" }).click();
  await page.getByLabel("Signal type").selectOption("recording");
  await page.getByLabel("Sample rate (Hz)").fill("360");
  await page.locator('input[type="file"]').setInputFiles({
    name: "timing-test.csv", mimeType: "text/csv", buffer: Buffer.from("ecg,peak\n" + rows.join("\n")),
  });
  await page.getByRole("button", { name: "Analyze signal" }).click();
  await expect(page.getByRole("heading", { name: "Recording timing" })).toBeVisible();
  await expect(page.getByText("60.0 bpm")).toBeVisible();
  await page.getByLabel("Recording beat").selectOption("1");
  await expect(page.getByText("Annotated CSV · Source sample 453")).toBeVisible();
  await page.getByLabel("Analysis model").selectOption("pca");
  await expect(page.getByLabel("Beat assessment")).toContainText("PCA reconstruction");
  await expect(page.getByLabel("Recording beat")).toHaveValue("1");
  await navigate(page, "Compare models");
  await expect(page.locator("main h1")).toHaveCount(1);
  await expect(page.getByText("Annotated CSV · Source sample 453")).toBeVisible();
  await expect(page.getByLabel("Shared cursor")).toHaveCount(2);
  await navigate(page, "Reports");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PDF" }).click();
  expect((await download).suggestedFilename()).toBe("pulsewatcher-research.pdf");
});

test("responsive views, collapsible navigation and accessibility checks", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await ready(page);
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(9, 11, 19)");
  const scan = () => new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
  expect((await scan()).violations).toEqual([]);
  await navigate(page, "Explain residuals");
  await expect(page.getByRole("heading", { name: "Residual heatmap" })).toBeVisible();
  expect((await scan()).violations).toEqual([]);
  await page.setViewportSize({ width: 390, height: 844 });
  const menu = page.getByRole("button", { name: "Open navigation" });
  await menu.click();
  await page.keyboard.press("Escape");
  await expect(menu).toBeFocused();
  await page.getByRole("button", { name: "Use light theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(242, 244, 254)");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await navigate(page, "Model evaluation");
  await expect(page.getByRole("heading", { name: "Confusion matrix" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  expect((await scan()).violations).toEqual([]);
});

test("anatomy explorer loads local model without altering the selected beat", async ({ page, request }) => {
  await ready(page);
  await expect(page.getByRole("heading", { name: "Cardiac anatomy" })).toBeVisible();
  const model = await request.get("/heart.glb");
  expect(model.ok()).toBe(true);
  expect((await model.body()).subarray(0, 4).toString()).toBe("glTF");
  const viewer = page.locator(".heart-canvas");
  const controls = page.getByRole("button", { name: "Zoom in heart" });
  await expect.poll(async () => (await viewer.getAttribute("data-ready")) === "true"
    || await page.getByText("3D rendering unavailable on this device.").isVisible()).toBe(true);
  const previous = await page.getByLabel("Beat assessment").innerText();
  if (await controls.isEnabled()) {
    await controls.click();
    await page.getByRole("button", { name: "Auto rotate" }).click();
    await expect(page.getByRole("button", { name: "Auto rotate" })).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("button", { name: "Reset heart view" }).click();
    await expect(page.getByRole("button", { name: "Auto rotate" })).toHaveAttribute("aria-pressed", "false");
  } else {
    await expect(page.getByText("3D rendering unavailable on this device.")).toBeVisible();
  }
  expect(await page.getByLabel("Beat assessment").innerText()).toBe(previous);
});

test("overview opens the analysis and the selected beat can be compared", async ({ page }) => {
  await ready(page);
  await expect(page.getByLabel("Selected normalized ECG beat")).toBeVisible();
  await page.getByRole("button", { name: "Explore ECG analysis" }).click();
  await expect(page).toHaveURL(/#analysis$/);
  await navigate(page, "Compare models");
  await expect(page.locator("main h1")).toHaveCount(1);
  const sliders = page.getByLabel("Shared cursor");
  await expect(sliders).toHaveCount(2);
  await expect(page.locator(".paired")).toContainText("Patch LSTM");
  await expect(page.locator(".model-caution")).toContainText("false alarms");
  await sliders.first().focus();
  await page.keyboard.press("ArrowLeft");
  await expect(sliders.last()).toHaveValue("92");
  await page.getByLabel("Compare with").selectOption("cnn");
  await expect(page.locator(".paired")).toContainText("1D CNN");
  await expect(sliders.last()).toHaveValue("92");
  await navigate(page, "Overview");
  await page.getByRole("button", { name: "Replay beat" }).click();
  await expect(page).toHaveURL(/#simulation$/);
  await expect(page.locator("main h1")).toHaveCount(1);
});
