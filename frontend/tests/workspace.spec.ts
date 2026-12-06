import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

async function ready(page: Page) {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Beat reconstruction" })).toBeVisible();
}

test("real reconstructions, research navigation, thresholds and report", async ({ page }) => {
  const consoleErrors: string[] = [];
  page.on("pageerror", (error) => consoleErrors.push(error.message));
  await ready(page);
  await expect(page.getByText("MIT-BIH 100 · MLII · Annotation N")).toBeVisible();
  const cursor = page.getByRole("slider", { name: "Inspect sample" });
  await cursor.focus();
  await page.keyboard.press("ArrowRight");
  await expect(cursor).toHaveValue("94");
  await page.getByRole("button", { name: "Zoom in around inspected sample" }).click();
  await expect(page.getByRole("button", { name: "Zoom out" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Replay beat" }).click();
  await expect(page.getByRole("button", { name: "Stop replay" })).toBeVisible();
  await page.getByRole("button", { name: "Stop replay" }).click();
  await page.getByLabel("Reference annotation group").selectOption("other");
  await expect(page.getByText("MIT-BIH 100 · MLII · Annotation A")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export PDF" }).click();
  expect((await download).suggestedFilename()).toBe("pulsewatcher-research.pdf");
  await page.getByRole("link", { name: "Model evaluation" }).click();
  await expect(page.getByRole("heading", { name: "Model comparison" })).toBeVisible();
  await expect(page.getByText("Validation lead")).toBeVisible();
  await page.getByRole("button", { name: "ROC", exact: true }).click();
  await expect(page.getByLabel("Receiver operating characteristic curve")).toBeVisible();
  await page.getByLabel("Reference error percentile").selectOption("90");
  await expect(page.getByLabel("Reference error percentile")).toHaveValue("90");
  await page.getByRole("link", { name: "Session history" }).click();
  await expect(page.getByRole("heading", { name: "Analysis history" })).toBeVisible();
  await page.getByRole("button", { name: "Clear history" }).click();
  await expect(page.getByRole("heading", { name: "No analyses in this session" })).toBeVisible();
  expect(consoleErrors).toEqual([]);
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
});

test("responsive light and dark views pass automated accessibility checks", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await ready(page);
  expect((await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations).toEqual([]);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Use dark theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole("link", { name: "Model evaluation" }).click();
  await expect(page.getByRole("heading", { name: "Confusion matrix" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  expect((await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze()).violations).toEqual([]);
});
