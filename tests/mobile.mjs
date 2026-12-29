import { chromium, webkit, devices } from "playwright";
import { existsSync } from "node:fs";
import assert from "node:assert/strict";

const engine = process.argv[2] === "webkit" ? webkit : chromium;
const browser = await engine.launch(process.env.SINGLE_PROCESS && engine === chromium
  ? {args:["--single-process","--no-zygote"]} : {});
try {
  const page = await browser.newPage({...devices["iPhone 15 Pro"], viewport:{width:402,height:874}});
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    const file = "dist"+decodeURI(url.pathname)+(url.pathname.endsWith("/") ? "index.html" : "");
    return url.hostname === "localhost" && existsSync(file) ? route.fulfill({path:file}) : route.abort();
  });
  async function open(path) {
    await page.goto("http://localhost/"+path);
    await page.evaluate(() => document.fonts.ready);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),path);
  }

  for (const prefix of ["","ru/"]) {
    await page.setViewportSize({width:402,height:874});
    await page.goto("http://localhost/"+prefix+"nir/");
    await page.waitForURL("**/materials/nir/");
    const periods = page.locator(".archive-period");
    assert.equal(await page.locator(".archive-period[open]").count(),1);
    assert(await page.locator("tbody tr").count() >= 401);
    const first = periods.first().locator("tbody tr").first();
    await first.locator(".row-toggle").click();
    assert(await first.locator("td").last().isVisible());
    const query = page.locator("#archive-query");
    await query.fill(prefix ? "Киселев 2026" : "Kiselev 2026");
    assert(await page.locator("tbody tr:visible").count());
    await page.locator(".toc-trigger").click();
    await page.locator("#toc-list a").last().click();
    await page.waitForSelector(".archive-period:last-of-type[open]");
    assert.equal(await query.inputValue(),"");
    await page.reload();
    await page.waitForSelector(".archive-period:last-of-type[open]");
    await page.goto("http://localhost/"+prefix+"nir/#masters-students-2nd-year-1");
    await page.waitForURL("**/materials/nir/#masters-students-2nd-year-1");
    await page.evaluate(() => document.fonts.ready);
    await page.waitForSelector(":target");
    const top = await page.locator(":target").evaluate(h => h.getBoundingClientRect().top);
    assert(top >= 65 && top < 874, String(top));
    await open(prefix+"materials/nir-credit/");
    for (const todo of await page.locator(".todo").all()) assert.equal(await todo.evaluate(el => getComputedStyle(el).color),"rgb(224, 0, 0)");
    await page.locator('main a[href$="/nir/#edit-options"]').click();
    await page.waitForSelector("#edit-options:popover-open .edit-action");
    assert((await page.locator(".edit-action").first().getAttribute("href")).includes("content%2Fresearch%2Freports"));

    await page.setViewportSize({width:568,height:320});
    for (const path of ["materials/nir","materials/thesis","students","course/deep_learning"]) {
      await open(prefix+path+"/");
      await page.locator(".edit-floating-btn").click();
      const input = page.locator("#edit-options input");
      if (await input.count()) await input.fill(prefix ? "Киселев" : "Kiselev");
      const result = page.locator(".edit-list a:visible").first();
      await result.focus();
      await page.waitForFunction(() => {
        const panel = document.querySelector("#edit-options");
        const box = document.activeElement.getBoundingClientRect();
        return box.top >= panel.querySelector("header").getBoundingClientRect().bottom - 1 &&
          box.bottom <= panel.getBoundingClientRect().bottom + 1;
      });
      assert((await result.getAttribute("href")).includes(path.startsWith("materials") ? "/kiselev_ns.yml" : "/edit/"));
      await page.keyboard.press("Escape");
      await page.waitForSelector("#edit-options",{state:"hidden"});
    }
    await open(prefix+"education/");
    assert.equal(await page.locator(".timetable").first().evaluate(t => t.scrollWidth <= t.parentElement.clientWidth+1),true);
    await open(prefix+"course/deep_learning/");
    const file = await page.locator('.course-materials a[href$=".pdf"]').first().getAttribute("href");
    assert(existsSync("dist"+decodeURI(file)), file);

    await page.setViewportSize({width:390,height:844});
    await open(prefix+"materials/research-map/");
    const picker = page.locator(".research-map__controls select");
    const rows = page.locator(".research-map__work:not([hidden])");
    const total = await rows.count();
    assert(total > 0);
    assert(await page.locator(".research-map__svg").isHidden());
    await picker.selectOption({index:1});
    const selected = await rows.count();
    assert(selected > 0 && selected < total);
    await page.reload();
    await picker.waitFor();
    assert.equal(await rows.count(),selected);
    await rows.first().locator("button").click();
    assert.equal(await rows.count(),1);
    await page.goBack();
    assert.equal(await rows.count(),selected);
    await picker.selectOption("");
    assert.equal(await rows.count(),total);
    await page.locator(".research-map__ranked > summary").click();
    await page.locator(".research-map__ranked details summary").first().click();
    const pair = page.locator(".research-map__ranked button").first();
    const count = Number((await pair.textContent()).split("·").at(-1));
    await pair.click();
    assert.equal(await rows.count(),count);
    await page.locator(".research-map__controls button").click();
    assert(await page.locator(".research-map__svg").isVisible());
  }
  const figures = Promise.withResolvers();
  await page.route("**/images/blog/**",async route => {
    await figures.promise;
    await route.fallback();
  });
  await page.goto("http://localhost/materials/blog/fds/",{waitUntil:"domcontentloaded"});
  const photos = page.locator("article img");
  const sizes = () => photos.evaluateAll(images => images.map(i => [i.clientWidth,i.clientHeight]));
  const reserved = await sizes();
  figures.resolve();
  assert(reserved.length && reserved.every(([w,h]) => w > 0 && h > 0));
  await photos.evaluateAll(images => Promise.all(images.map(i => {i.loading="eager";return i.decode();})));
  assert.deepEqual(await sizes(),reserved);
  await open("ru/");
  const pause = page.locator(".carousel-pause");
  await pause.tap();
  assert.equal(await pause.textContent(),"Продолжить");
  await pause.tap();
  await page.waitForFunction(() => document.querySelector("#carousel-demo").scrollLeft > 0);
  await page.emulateMedia({reducedMotion:"reduce"});
  await pause.waitFor({state:"hidden"});
  await page.setViewportSize({width:1400,height:860});
  await open("materials/nir/");
  await page.locator(".edit-floating-btn").click();
  await page.locator("#archive-query").click();
  await page.keyboard.type("Kiselev");
  assert.equal(await page.locator("#archive-query").inputValue(),"Kiselev");
  assert.deepEqual(errors,[]);
  console.log(engine.name(),"mobile archive, edit links, timetable and lecture passed");
} finally {
  await browser.close();
}
