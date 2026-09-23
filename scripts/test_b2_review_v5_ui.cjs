const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright");

if (!process.env.B2_REVIEW_PACKAGE_DIR) {
  throw new Error("Set B2_REVIEW_PACKAGE_DIR to the extracted test package directory.");
}
const root = path.resolve(process.env.B2_REVIEW_PACKAGE_DIR);
const artifacts = path.resolve(process.env.B2_REVIEW_TEST_ARTIFACTS || path.join(root, "qa_artifacts"));
fs.mkdirSync(artifacts, { recursive: true });

(async () => {
  const browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}),
    headless: true
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 900 },
      acceptDownloads: true
    });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => {
      if (message.type() === "error") errors.push(message.text());
    });
    await page.goto(pathToFileURL(path.join(root, "index.html")).href);
    await page.locator(".case-row").first().waitFor();
    assert.equal(await page.locator(".case-row").count(), 50);
    const dimensions = await page.locator(".scan").evaluate(el => [el.naturalWidth, el.naturalHeight]);
    assert(dimensions[0] > 0 && dimensions[1] > 0, "source image is blank");
    assert.equal(await page.locator(".mask").evaluate(el => el.naturalWidth > 0), true);
    assert.equal(await page.locator(".thumbs button").count(), 2);
    await page.screenshot({ path: path.join(artifacts, "desktop.png"), fullPage: true });

    await page.locator("[data-overlay]").selectOption("0");
    assert.equal(await page.locator(".mask").count(), 0);
    await page.locator("[data-overlay]").selectOption("2");
    assert.equal(await page.locator(".mask").evaluate(el => el.naturalWidth > 0), true);
    await page.locator("[data-target-status]").selectOption("shown");
    await page.locator("[data-modality]").selectOption("b_mode");
    await page.locator("[data-b1-choice]").selectOption("none");
    await page.locator("[data-visual-status]").selectOption("visible");
    await page.locator("[data-visual-value]").selectOption("right");
    await page.locator("[data-slot-image='IMG-01']").check();
    await page.locator("[data-action='draw-slot']").click();
    const frame = page.locator("[data-frame]");
    const box = await frame.boundingBox();
    await page.mouse.move(box.x + box.width * .2, box.y + box.height * .2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * .5, box.y + box.height * .6, { steps: 5 });
    await page.mouse.up();
    assert.equal(await page.locator(".slot-box").count(), 1);
    await page.locator("[data-tab='report']").click();
    assert.equal(await page.locator("[data-report-value]").inputValue(), "right");
    const downloadPromise = page.waitForEvent("download");
    await page.locator("[data-action='export']").click();
    const download = await downloadPromise;
    const exportPath = path.join(artifacts, "review_export.json");
    await download.saveAs(exportPath);
    const saved = JSON.parse(fs.readFileSync(exportPath, "utf8"));
    const rec = saved.records[0];
    assert.equal(rec.gold_lesions[0].slots.laterality.value, "right");
    assert.equal(rec.medical_review.visual.L01.slots.laterality.value, "right");
    assert.equal(rec.medical_review.visual.L01.slots.laterality.image_ids[0], "IMG-01");
    assert(rec.medical_review.visual.L01.slots.laterality.evidence.box_xyxy_norm[2] > .3);
    assert.equal(rec.verification.status, "IN_PROGRESS");
    await page.reload();
    await page.locator(".case-row").first().waitFor();
    assert.equal(await page.locator("[data-tab='report']").count(), 1);
    await page.locator("[data-tab='visual']").click();
    assert.equal(await page.locator("[data-visual-value]").inputValue(), "right");
    await page.locator("[data-slot='echogenic_foci']").click();
    await page.locator("[data-visual-status]").selectOption("visible");
    await page.locator("[data-visual-value='none']").check();
    await page.locator("[data-visual-value='comet_tail']").check();
    assert.equal(await page.locator("[data-visual-value='none']").isChecked(), false);
    const anotherDownload = page.waitForEvent("download");
    await page.locator("[data-action='export']").click();
    await (await anotherDownload).saveAs(path.join(artifacts, "review_export_second.json"));
    const second = JSON.parse(fs.readFileSync(path.join(artifacts, "review_export_second.json"), "utf8"));
    assert.deepEqual(second.records[0].medical_review.visual.L01.slots.echogenic_foci.value, ["comet_tail"]);
    await page.locator("[data-import]").setInputFiles(exportPath);
    await page.locator("[data-slot='echogenic_foci']").click();
    await page.locator("[data-visual-value='none']").waitFor();
    assert.equal(await page.locator("[data-visual-value='comet_tail']").isChecked(), false);
    await page.locator("[data-case='49']").click();
    assert.equal(await page.locator(".case-title h1").textContent(), "DEV-0050");
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: path.join(artifacts, "mobile.png"), fullPage: true });
    const width = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (width[0] > width[1] + 2) console.log("OVERFLOW", await page.evaluate(() =>
      Array.from(document.querySelectorAll("html,body,header,main,.queue,.queue-list,.content,.viewer,.inspector,footer,.image-stage")).map(el => ({
        tag: el.tagName, cls: el.className, width: el.clientWidth, scroll: el.scrollWidth,
        right: el.getBoundingClientRect().right
      }))));
    assert(width[0] <= width[1] + 2, `mobile horizontal overflow: ${width}`);
    assert.equal(errors.length, 0, errors.join("\n"));
    console.log(JSON.stringify({ cases: 50, dimensions, screenshot_dir: artifacts,
      exported_visual: rec.medical_review.visual.L01.slots.laterality, browser_errors: errors.length }));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
