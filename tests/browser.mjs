import { chromium } from "playwright";
import { existsSync, readFileSync, mkdirSync, writeFileSync } from "node:fs";
import assert from "node:assert/strict";


const branch = process.env.SITE_TARGET === "production" ? "main" : "refactor/website";
const browser = await chromium.launch(process.env.SINGLE_PROCESS ? {args:["--single-process","--no-zygote"]} : {});
const page = await browser.newPage({reducedMotion:"reduce"});
let root;
const errors = [];
page.on("pageerror", e => { if (root === "dist") errors.push(e.message); });
await page.route("**/*", route => {
  const url = new URL(route.request().url());
  if (url.hostname !== "localhost") return route.abort();
  const path = root + url.pathname + (url.pathname.endsWith("/") ? "index.html" : "");
  return existsSync(path) ? route.fulfill({path}) : route.fulfill({status:404,body:"Missing"});
});
async function open(folder, path) {
  root = folder;
  await page.goto("http://localhost/"+(path ? path.replace(/\/$/,"")+"/" : ""));
  await page.evaluate(() => document.fonts.ready);
}
async function checkTemplates(template) {
  const local = await page.locator(".page-editor").getAttribute("data-local-root");
  const actions = page.locator(".edit-action");
  assert(await actions.count());
  for (const link of await actions.all()) {
    const file = "content/templates/"+template;
    assert.equal(await link.getAttribute("data-template"),file);
    const url = new URL(await link.getAttribute("href"));
    if (local) {
      assert.equal(decodeURI(url.href),"vscode://file"+process.cwd()+"/"+file);
      assert(await page.locator(".edit-create small").isVisible());
    } else {
      assert.equal(url.origin+url.pathname,"https://github.com/intsystems/intsystems.github.io/new/"+branch+"/");
      assert.equal(url.searchParams.get("filename"),await link.getAttribute("title"));
      assert.equal(url.searchParams.get("value"),readFileSync(file,"utf8"));
    }
  }
}

const paths = ["","admission","materials/blog","education","students","instructors","people/kiselev_ns","course/deep_learning","course",
  ...["scholarship","research-map","paper_guidelines","seminars","templates","conferences","nir-credit"].map(p => "materials/"+p)];
const shots = ".astro/comparison";
const mismatches = [];
mkdirSync(shots,{recursive:true});
try {
  for (const width of [390,1280]) {
    await page.setViewportSize({width,height:900});
    for (const lang of ["","ru/"]) for (const route of paths) {
      const path = lang + route;
      const images = [];
      const texts = [];
      for (const folder of ["_site","dist"]) {
        await open(folder,path);
        await page.locator("img.profile-thumbnail").evaluateAll(images => {
          for (const image of images) {
            image.decoding = "sync";
            image.loading = "eager";
          }
        });
        await page.waitForFunction(() => [...document.querySelectorAll("img.profile-thumbnail")]
          .every(image => image.complete && image.naturalWidth > 0));
        assert.equal(await page.locator("h1").count(),1,path);
        if (path === "ru/instructors") {
          const heading = page.locator("h2").nth(2);
          if (folder === "_site") await heading.evaluate(el => el.textContent = "PhD");
          else assert.equal(await heading.innerText(),"PhD");
        }
        if (route === "") {
          await page.addStyleTag({content:".fade-in-section,.fade-in-left,.fade-in-right{opacity:1!important;transition:none!important;transform:none!important}"});
          await page.locator("main img").evaluateAll(images => Promise.all(images.map(i => {i.loading="eager";return i.decode();})));
        }
        // English fallback labels and subscription controls only exist in Astro.
        await page.locator(".original-language,.map-coverage,.calendar-links,.semester-status").evaluateAll(nodes => nodes.forEach(n => n.remove()));
        if (route === "materials/conferences") await page.locator("time[datetime]").evaluateAll(nodes => {
          for (const node of nodes) {
            const date = new Date(node.dateTime);
            node.textContent = date.toLocaleDateString("en-US",{timeZone:"UTC",month:"short",day:"2-digit",year:"numeric"});
          }
        });
        texts.push(await page.locator("main").evaluate(el => el.innerText.replace(/\s+/g," ").trim()));
        if (["","materials/blog","instructors","course","course/deep_learning"].includes(route)) await page.addStyleTag({content:".edit-floating-btn {visibility:hidden!important}"});
        // Astro also links students who have no legacy profile.
        if (route === "students") await page.addStyleTag({content:".roster a{text-decoration:none!important}"});
        // Jekyll has no seasonal decorations. Compare the underlying pages.
        images.push(await page.screenshot({
          fullPage:true, animations:"disabled",
          style:".garland,.santa-hat::after,.hero__snow{display:none!important}",
        }));
      }
      if (texts[0] !== texts[1]) {
        const i = Array.from(texts[0]).findIndex((c,i) => texts[1][i] !== c);
        mismatches.push(path);
        console.log("text",path,texts.map(t => t.slice(Math.max(0,i-15),i+65)));
      }
      if (!images[0].equals(images[1])) {
        mismatches.push(width+" "+path);
        console.log("pixels",width,path);
        images.forEach((img,i) => writeFileSync(shots+"/"+width+"-"+path.replaceAll("/","-")+"-"+i+".png",img));
      }
      await page.addStyleTag({content:".edit-floating-btn {visibility:visible!important}"});
      const direct = page.locator("a.edit-floating-btn");
      if (await direct.count()) {
        const local = await page.locator(".page-editor").getAttribute("data-local-root");
        const url = local ? "vscode://file"+process.cwd()+"/" : "https://github.com/intsystems/intsystems.github.io/edit/"+branch+"/";
        const folder = "content/pages/"+route.split("/").at(-1)+"/";
        const source = route === "people/kiselev_ns" ? "content/people/kiselev_ns.md"
          : folder+(lang && existsSync(folder+"ru.md") ? "ru.md" : "en.md");
        assert.equal(decodeURI(await direct.getAttribute("href")),url+source);
        continue;
      }
      await page.locator(".edit-floating-btn").click();
      if (route === "students") await checkTemplates("student.md");
      if (route === "instructors") await checkTemplates("instructor.md");
      if (route === "course") await checkTemplates("course.md");
      if (route === "materials/blog") await checkTemplates("post.md");
      assert(await page.locator("#edit-options").isVisible(),path);
      const menu = page.locator("#edit-options");
      const box = await menu.boundingBox();
      assert(box.x >= 0 && box.x + box.width <= width && box.y > 0 && box.y + box.height <= 900);
      const local = await page.locator(".page-editor").getAttribute("data-local-root");
      const prefix = local ? "vscode://file"+process.cwd()+"/" : "https://github.com/intsystems/intsystems.github.io/edit/"+branch+"/";
      const targets = await menu.locator("a[data-file]").evaluateAll(nodes => nodes.map(n => [n.href,n.dataset.file]));
      for (const [url,file] of targets) assert.equal(decodeURI(url),prefix+file);
      const links = targets.map(([,file]) => file);
      await page.keyboard.press("Escape");
      assert(await menu.isHidden(),path);
      await page.click(".edit-floating-btn");
      await page.click(".edit-close");
      assert(await menu.isHidden(),path);
      if (route === "education") assert(links.includes("content/schedule/fall_2026.yml"));
      if (route === "people/kiselev_ns") assert(links.includes("content/people/kiselev_ns.ru.md"));
      if (route === "course/deep_learning") assert(links.includes("_data/courses/deep_learning.yml"));
    }
  }
  for (const lang of ["","ru/"]) for (const archive of ["nir","thesis"]) {
    const path = lang+"materials/"+archive;
    const snapshots = [];
    for (const folder of ["_site","dist"]) {
      await open(folder,path);
      snapshots.push(await page.locator("main").evaluate(main => ({
        headings:[...main.querySelectorAll("h1,h3,h4")].map(el => [el.id,el.textContent]),
        rows:[...main.querySelectorAll("tbody tr")].map(row => ({
          text:[...row.cells].map(cell => cell.textContent.trim()).join(" ").replace(/\s+/g," ").trim(),
          links:[...row.querySelectorAll("a[href]")].map(a => a.getAttribute("href")).filter(Boolean),
        })).filter(row => row.text),
      })));
    }
    const [baseline,preview] = snapshots;
    for (const row of baseline.rows) {
      if (row.text.includes("functional brain mapping Maxim Sharaev Slides Code")) row.text = row.text.replace("Slides Code","Slides, Code");
      row.links = row.links.map(link => link.startsWith("[http://www.machinelearning.ru/") ? "http://www.ccas.ru/strijov/" : link);
    }
    assert.deepEqual(preview.headings,baseline.headings,path);
    assert.equal(preview.rows.length,baseline.rows.length,path);
    preview.rows.forEach((row,i) => assert.deepEqual(row,baseline.rows[i],path+" row "+(i+1)));
    await page.locator(".edit-floating-btn").click();
    const search = page.locator("#edit-options input");
    await search.fill("zzzzz-unknown");
    assert(await page.locator("#edit-options [role=status]").isVisible());
    await search.fill(lang ? "Киселев 2026" : "Nikita Kiselev");
    const options = page.locator("#edit-options a:not(.edit-action):visible");
    assert(await options.count() > 0);
    const target = archive === "nir" ? "reports/fall_2026" : "theses/2026";
    assert((await options.first().getAttribute("href")).endsWith("/"+target+"/kiselev_ns.yml"));
    assert(await page.locator("#toc-list a").count() > 0);
    await checkTemplates(archive === "nir" ? "report.yml" : "thesis.yml");
  }
  for (const prefix of ["","ru/"]) {
    await page.setViewportSize({width:1280,height:900});
    await open("dist",prefix+"materials/research-map");
    const rows = page.locator(".research-map__work:not([hidden])");
    const topic = page.locator("button[data-topic]").first();
    await topic.click();
    assert.equal(await rows.count(),Number(await topic.locator("span").innerText()));
    assert(await rows.count() > 0);
    await rows.first().locator("button").click();
    assert.equal(await rows.count(),1);
    await page.locator("[data-reset]").click();
    assert.equal(await rows.count(),await page.locator(".research-map__work").count());
    const hub = page.locator(".research-map__hub").first();
    await hub.press("Enter");
    assert.equal(await hub.getAttribute("aria-pressed"),"true");
    assert(await rows.count()>0);
    const svg = page.locator(".research-map__svg");
    const initial = await svg.getAttribute("viewBox");
    await page.click('[data-zoom="in"]');
    assert.notEqual(await svg.getAttribute("viewBox"),initial);
    await page.click('[data-zoom="reset"]');
    assert.equal(await svg.getAttribute("viewBox"),initial);
  }
  assert.deepEqual(errors,[]);
  assert.deepEqual(mismatches,[]);
  console.log("64 visual comparisons, map interactions, four archive checks, source links and templates passed");
} finally { await browser.close(); }
