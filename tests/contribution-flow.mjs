import assert from "node:assert/strict";
import {execFileSync,spawnSync} from "node:child_process";
import {cpSync,existsSync,mkdirSync,mkdtempDisposableSync,readFileSync,symlinkSync,writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {dirname,join,resolve} from "node:path";
import {chromium} from "playwright";

const branch = process.env.SITE_TARGET === "production" ? "main" : "refactor/website";
const root = process.cwd();
const sandbox = mkdtempDisposableSync(join(tmpdir(),"website-edits-"));
const browser = await chromium.launch(process.env.SINGLE_PROCESS ? {args:["--single-process","--no-zygote"]} : {});
const read = file => readFileSync(file,"utf8");
const profile = "content/people/testov_fixture.md";


try {
  for (const file of ["src","content","redirects","_data","_i18n","_config.yml","package.json","astro.config.mjs","tools"]) {
    cpSync(file,join(sandbox.path,file),{recursive:true});
  }
  symlinkSync(resolve("node_modules"),join(sandbox.path,"node_modules"),"dir");
  symlinkSync(resolve("images"),join(sandbox.path,"images"),"dir");
  process.chdir(sandbox.path);
  const page = await browser.newPage({viewport:{width:390,height:840}});
  page.setDefaultTimeout(5000);
  await page.route("**/*",route => {
    const url = new URL(route.request().url());
    if (url.hostname !== "localhost") return route.abort();
    const file = join(root,"dist",url.pathname,url.pathname.endsWith("/") ? "index.html" : "");
    return existsSync(file) ? route.fulfill({path:file}) : route.fulfill({status:404,body:"Missing"});
  });

  for (const lang of ["","ru/"]) {
    await page.setViewportSize({width:320,height:568});
    await page.goto("http://localhost/"+lang);
    await page.evaluate(() => document.fonts.ready);
    const about = page.locator("main section").first();
    assert(await about.evaluate(el => getComputedStyle(el).opacity === "1"
      && el.querySelector("h2").getBoundingClientRect().bottom <= innerHeight && scrollY === 0));

    const toggle = page.locator(".navbar-toggle");
    const menu = page.locator("#navbar");
    await toggle.click();
    assert.equal(await toggle.getAttribute("aria-expanded"),"true");
    await menu.locator(".dropdown-toggle").first().click();
    assert(await menu.locator(".dropdown-menu").first().isVisible());
    assert(await menu.evaluate(el => el.scrollHeight > el.clientHeight
      && el.getBoundingClientRect().bottom <= innerHeight));
    await page.keyboard.press("Escape");
    assert(await menu.isVisible());
    await page.keyboard.press("Escape");
    assert(await menu.isHidden());
    assert(await toggle.evaluate(el => el === document.activeElement));
    await toggle.click();
    await page.mouse.click(4,200);
    assert(await menu.isHidden());
    await toggle.click();
    await page.setViewportSize({width:1153,height:840});
    await page.waitForSelector('.navbar-toggle[aria-expanded="false"]', {state:"attached"});
    assert(await page.locator(".navbar-logo").isVisible());
    assert(await menu.isVisible());
  }
  await page.setViewportSize({width:390,height:840});

  async function create(route,path,template,values) {
    await page.goto("http://localhost/"+route+"/");
    await page.click(".edit-floating-btn");
    const filename = path.replace("testov_fixture","lastname_ii").replace("primerova_m","lastname_ii").replace("sample_course","course_id").replace("sample-post","article-slug");
    const link = page.locator('.edit-action[title="'+filename+'"]');
    assert(await link.isVisible(),filename);
    const file = "content/templates/"+template;
    const url = new URL(await link.getAttribute("href"));
    let source = read(file);
    if (url.protocol === "vscode:") {
      assert.equal(decodeURI(url.href),"vscode://file"+root+"/"+file);
    } else {
      assert.equal(url.origin+url.pathname,"https://github.com/intsystems/intsystems.github.io/new/"+branch+"/");
      assert.equal(url.searchParams.get("filename"),filename);
      assert.equal(url.searchParams.get("value"),source);
    }
    for (const [key,value] of Object.entries(values)) {
      assert(source.includes(key),key);
      source = source.replaceAll(key,value);
    }
    mkdirSync(dirname(path),{recursive:true});
    writeFileSync(path,source,{flag:"wx"});
  }

  await page.goto("http://localhost/ru/materials/nir/");
  const template = await page.locator('.edit-action[data-template="content/templates/report.yml"]').last().getAttribute("title");
  const period = template.split("/").at(-2);
  const [season,year] = period.split("_");
  const start = season === "spring" ? "fall_"+(Number(year)-1) : "spring_"+year;
  const next = season === "spring" ? "fall_"+year : "spring_"+(Number(year)+1);
  const report = "content/research/reports/"+period+"/testov_fixture.yml";
  const thesis = "content/research/theses/"+year+"/testov_fixture.yml";

  await create("ru/students",profile,"student.md",{
    'en: ""':'en: "Ivan Testov"','ru: ""':'ru: "Тестов Иван Петрович"',
    "level: bachelor":"level: master",spring_YYYY:start,
    "# supervisors: [lastname_ii]":"supervisors: [primerova_m]",
  });
  const original = read(profile);
  writeFileSync(profile,original+"\nMy **first** biography.\n");
  writeFileSync("content/people/testov_fixture.ru.md","Биография для проверки.\n");
  await create("instructors","content/people/primerova_m.md","instructor.md",{
    'en: ""':'en: "Maria Primerova"','ru: ""':'ru: "Примерова Мария"',YYYY:"2024",
  });
  await create("course","content/courses/sample_course/index.md","course.md",{
    'en: ""':'en: "Sample course"','ru: ""':'ru: "Пример курса"',
    "# lecturers: [lastname_ii]":"lecturers: [primerova_m]",
  });
  await create("ru/materials/blog","content/blog/sample-post.md","post.md",{
    'title: ""':'title: "Sample post"',"YYYY-MM-DD":"2026-12-20\nupdated: 2026-12-21",
    "authors: []":"authors: [Ivan Testov]",'summary: ""':'summary: "Research notes"',
    "## Introduction":"## Introduction\n\nAn equation $x_i + y_i$.",
  });
  const values = {lastname_ii:"testov_fixture",supervisor_id:"primerova_m",'url: ""':'url: "https://example.org/paper"'};
  await create("ru/materials/nir",report,"report.yml",{
    ...values,"level: bachelor":"level: master",'title: ""':'title: "Example report"',
  });
  await create("materials/thesis",thesis,"thesis.yml",{...values,'title: ""':'title: "Example thesis"'});

  writeFileSync("cohort.tsv","Петров Пётр\tPetr Petrov\tprimerova_m\n");
  const patch = execFileSync(process.execPath,["tools/import-cohort.mjs","phd","fall_2026","cohort.tsv"]);
  execFileSync("git",["apply","--check","-"],{input:patch});
  execFileSync("git",["apply","-"],{input:patch});
  assert(read("content/people/petrov_p.md").startsWith("---\n"));

  const materials = "_data/courses/deep_learning.yml";
  const sheet = "https://example.org/grades?course=dl&year=2027";
  writeFileSync(materials,read(materials).replace(/^grades: .*$/m,"grades: "+sheet));

  const build = () => execFileSync("node_modules/.bin/astro",["build"],{stdio:["ignore","ignore","inherit"]});
  build();
  for (const prefix of ["","ru/"]) {
    const html = path => read("dist/"+prefix+path+"/index.html");
    assert(html("people/testov_fixture").includes(prefix ? "Биография для проверки" : "My <strong>first</strong> biography"));
    assert(html("materials/blog").includes('href="/materials/blog/sample-post/"'));
    const article = html("materials/blog/sample-post");
    assert(article.includes("content/blog/sample-post.md"));
    assert(article.includes('"datePublished":"2026-12-20T00:00:00+03:00"'));
    assert(article.includes('"dateModified":"2026-12-21T00:00:00+03:00"'));
    assert(article.includes("Updated December 21, 2026"));
    assert(read("dist/"+prefix+"feed/blog.xml").includes(
      "<published>2026-12-20T00:00:00+03:00</published><updated>2026-12-21T00:00:00+03:00</updated>"));
    assert(html("materials/blog/sample-post").includes("\\(x_i + y_i\\)"));
    assert(read("dist/"+prefix+"feed/blog.xml").includes("/materials/blog/sample-post/"));
    assert.equal(html("course/deep_learning").split('href="'+sheet.replace("&","&amp;")+'"').length-1,2);
    assert(html("students").includes("/people/petrov_p/"));
    assert(html("course/sample_course").includes("/people/primerova_m/"));
    assert(html("people/primerova_m").includes("/course/sample_course/"));
    assert(html("materials/nir").includes("Example report"));
    assert(html("materials/thesis").includes("Example thesis"));
  }

  const graduation = original.replace("\n---\n",`\n    end: ${period}\n    outcome: graduated\n  - level: phd\n    start: ${next}\n---\n`);
  writeFileSync(profile,graduation);
  build();
  assert(read("dist/people/testov_fixture/index.html").includes("Graduation"));
  assert(read("dist/materials/nir/index.html").includes("Example report"));
  writeFileSync(profile,graduation.replace("end: "+period,"end: "+start));
  const rejected = spawnSync("node_modules/.bin/astro",["build"],{encoding:"utf8"});
  assert.notEqual(rejected.status,0);
  assert(rejected.stderr.includes(report+":4:"),rejected.stderr);
  assert.match(rejected.stderr,/No matching enrollment/);
  writeFileSync(profile,graduation);
  const post = "content/blog/sample-post.md";
  writeFileSync(post,read(post).replace("updated: 2026-12-21","updated: 2026-12-19"));
  const badDate = spawnSync("node_modules/.bin/astro",["build"],{encoding:"utf8"});
  assert.notEqual(badDate.status,0);
  assert(badDate.stderr.includes(post+": publication and revision dates"),badDate.stderr);
  console.log("Direct source edits, all six templates, cohort import, enrollment history and invalid edit rejection passed.");
} finally {
  process.chdir(root);
  await browser.close();
  sandbox.remove();
}
