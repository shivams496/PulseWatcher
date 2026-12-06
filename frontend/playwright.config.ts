import { defineConfig } from "@playwright/test";

const browser = process.env.PULSE_CHROMIUM;

export default defineConfig({
  testDir: "./tests",
  fullyParallel: true,
  retries: 0,
  workers: 2,
  timeout: 35_000,
  use: {
    baseURL: process.env.PULSE_TEST_URL ?? "http://127.0.0.1:3000",
    browserName: "chromium",
    launchOptions: browser ? { executablePath: browser } : {},
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  reporter: "list",
});
