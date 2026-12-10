// Drives the real UI with Playwright and saves screenshots for the report.  Usage:  node scripts/capture_screenshots.mjs [baseUrl]
// Requires a running server (python run.py) and `npm i playwright` (or a global Playwright install).
import { createRequire } from "module";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const base = process.argv[2] || "http://127.0.0.1:8000";
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "docs", "screenshots");
fs.mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1360, height: 900 }, deviceScaleFactor: 2 });
const page = await ctx.newPage();
const problems = [];
page.on("console", (m) => m.type() === "error" && problems.push("console: " + m.text()));
page.on("pageerror", (e) => problems.push("pageerror: " + e.message));
const shot = async (name, full = false) => { await page.waitForTimeout(500); await page.screenshot({ path: path.join(out, name + ".png"), fullPage: full }); console.log("saved", name); };
const waitDone = async () => { await page.waitForSelector(".pill:has-text(\"Completed\")", { timeout: 180000 }); };

await page.goto(base + "/#/");
await page.waitForSelector("text=Try a sample");
await shot("01_dashboard");

// load the lecture sample and capture the agents while they work
const card = page.locator("div.card.flat", { hasText: "Introduction to Machine Learning" }).first();
await card.getByRole("button", { name: "Load" }).click();
await page.waitForURL(/#\/r\/.+\/agents/);
await page.waitForSelector("text=Plan & task graph");
await page.waitForTimeout(1500);
await shot("02_agents_running", true);
await waitDone();
await page.waitForTimeout(1500);
await shot("03_agents_complete", true);
const rid = page.url().match(/#\/r\/([^/]+)/)[1];

for (const [tab, name, full] of [["overview", "04_overview", true], ["transcript", "05_transcript", false], ["topics", "06_topics", true], ["insights", "07_insights", true], ["export", "10_export", false]]) {
  await page.goto(`${base}/#/r/${rid}/${tab}`);
  await page.waitForTimeout(1200);
  if (tab === "transcript") { await page.locator(".seg").nth(6).locator(".ts").click(); await page.waitForTimeout(800); }
  if (tab === "export") { await page.getByRole("button", { name: "Preview report" }).click(); await page.waitForSelector("text=Review and approve"); }
  await shot(name, full);
}

// grounded chat with citations
await page.goto(`${base}/#/r/${rid}/chat`);
await page.getByPlaceholder("Ask a question…").fill("What is the difference between classification and regression?");
await page.getByRole("button", { name: "Ask", exact: true }).click();
await page.waitForSelector(".source", { timeout: 60000 });
await shot("08_chat", true);

// translation tab (offline mode says so honestly)
await page.goto(`${base}/#/r/${rid}/translation`);
await shot("09_translation", false);

await page.goto(`${base}/#/library`); await page.waitForTimeout(800); await shot("11_library");
await page.goto(`${base}/#/search`); await page.getByPlaceholder("e.g. neural networks").fill("neural networks"); await page.getByRole("button", { name: "Search", exact: true }).click(); await page.waitForTimeout(1500); await shot("12_search");

// mobile
const m = await browser.newContext({ viewport: { width: 390, height: 800 }, deviceScaleFactor: 2 });
const mp = await m.newPage(); await mp.goto(`${base}/#/r/${rid}/overview`); await mp.waitForTimeout(1500); await mp.screenshot({ path: path.join(out, "13_mobile.png") });

console.log(problems.length ? "PROBLEMS:\n" + problems.join("\n") : "no console errors");
await browser.close();
