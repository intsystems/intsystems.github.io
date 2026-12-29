import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";

const pages = dir => readdirSync(dir,{recursive:true}).filter(file => file.endsWith("index.html"));
const production = process.env.SITE_TARGET === "production";
const editor = "https://github.com/intsystems/intsystems.github.io/edit/"+(production ? "main/" : "refactor/website/");
const html = path => readFileSync("dist/" + path + "/index.html","utf8");

test("The preview uses the current tab icons and fallback", () => {
  const logo = "images/logo/";
  assert.deepEqual(readFileSync("dist/favicon.ico"), readFileSync(logo + "favicon.ico"));
  for (const route of ["", "ru/", "education/", "ru/education/"]) {
    const page = readFileSync("dist/" + route + "index.html","utf8");
    for (const file of ["favicon.ico","icon-16.png","icon-32.png","apple-touch-icon.png"]) {
      assert(page.includes('href="/' + logo + file + '"'),route + file);
      assert.deepEqual(readFileSync("dist/"+logo+file),readFileSync(logo+file));
    }
  }
});

test("Every existing directory route survives the preview build", {skip:!existsSync("_site/index.html")}, () => {
  for (const file of pages("_site")) assert(existsSync("dist/" + file),file);
});

test("Sitemaps list existing canonical pages and all published profiles once", () => {
  for (const root of existsSync("_site/index.html") ? ["_site","dist"] : ["dist"]) for (const prefix of ["","ru/"]) {
    const dir = root+"/"+prefix;
    const xml = readFileSync(dir+"sitemap.xml","utf8");
    const urls = Array.from(xml.matchAll(/<loc>([^<]+)<\/loc>/g),m => m[1]);
    const listed = new Set(urls);
    assert.equal(listed.size,urls.length,dir);
    for (const url of urls) {
      const file = root + decodeURI(new URL(url).pathname);
      assert(existsSync(file),file);
      if (file.endsWith("/")) {
        const page = readFileSync(file+"index.html","utf8");
        assert(page.includes('rel="canonical" href="'+url+'"'),url);
      }
    }
    for (const profile of pages(dir+"people")) {
      if (profile === "index.html") continue;
      const path = prefix+"people/"+profile.replace(/index.html$/,"");
      assert(listed.has("https://intsystems.github.io/"+path),dir+profile);
    }
  }
});

test("Canonical pages have search previews, indexable HTML and reciprocal language links", () => {
  const summaries = new Map();
  const origin = "https://intsystems.github.io";
  const urls = new Set(["","ru/"].flatMap(prefix =>
    Array.from(readFileSync("dist/"+prefix+"sitemap.xml","utf8").matchAll(/<loc>([^<]+\/)<\/loc>/g),m => m[1])));
  for (const file of pages("dist")) {
    if (file.startsWith("files/")) continue;
    const page = readFileSync("dist/"+file,"utf8");
    if (page.includes('http-equiv="refresh"')) continue;
    const url = origin+"/"+file.slice(0,-10);
    const canonical = page.match(/<link rel="canonical" href="([^"]+)"/)[1];
    assert(urls.has(canonical),file);
    assert.equal(urls.has(url),canonical === url,file);
    assert.match(page,/<meta name="robots" content="index, follow/,file);
    if (url !== canonical) continue;
    const summary = page.match(/<meta name="description" content="([^"]+)"/)?.[1];
    assert(summary?.trim(),file);
    assert(page.includes('property="og:description" content="'+summary+'"'),file);
    assert(page.includes('name="twitter:description" content="'+summary+'"'),file);
    if (summaries.has(summary)) console.warn("Shared description",summaries.get(summary),file);
    summaries.set(summary,file);
    const lang = file.startsWith("ru/") ? "ru" : "en";
    const sibling = origin+(lang === "en" ? "/ru/" : "/")+file.replace(/^ru\//,"").slice(0,-10);
    const alternate = lang === "en" ? "ru" : "en";
    assert(page.includes('hreflang="'+lang+'" href="'+url+'"'),file);
    assert.equal(page.includes('hreflang="'+alternate+'" href="'+sibling+'"'),urls.has(sibling),file);
  }
});

test("Both blog indexes lead to the same canonical posts and only originals enter sitemaps", () => {
  const origin = "https://intsystems.github.io";
  const index = "/materials/blog/";
  const cards = page => Array.from(page.matchAll(/class="blog-card__link" href="([^"]+)"/g),m => m[1]);
  const posts = cards(html("materials/blog"));
  assert(posts.length > 0);
  assert.equal(new Set(posts).size,posts.length);
  for (const prefix of ["","ru/"]) {
    const page = html(prefix+"materials/blog");
    assert.deepEqual(cards(page),posts);
    const path = "/"+prefix+"materials/blog/";
    assert(page.includes('rel="canonical" href="'+origin+path+'"'));
    const sitemap = readFileSync("dist/"+prefix+"sitemap.xml","utf8");
    const listed = Array.from(sitemap.matchAll(/<loc>([^<]+)<\/loc>/g),m => m[1])
      .filter(url => url.startsWith(origin+path));
    const expected = prefix ? [origin+path] : [origin+index,...posts.map(post => origin+post)];
    assert.deepEqual(listed.sort(),expected.sort());
    for (const post of posts) {
      assert(post.startsWith(index),post);
      const article = html(prefix+post.slice(1,-1));
      assert(article.includes('rel="canonical" href="'+origin+post+'"'),post);
      assert(!article.includes('name="robots" content="noindex"'),post);
    }
  }
});

test("Legacy directory links redirect to the appropriate language", () => {
  for (const base of ["","ru/"]) assert(html(base+"nir").includes("0;URL=/"+base+"materials/nir/"));
  for (const base of ["","ru/"]) assert(html(base+"people").includes("0;URL=/"+base+"instructors/"));
});

test("Every migrated route renders, with local assets and real pencil destinations", () => {
  const migrated = pages("dist").filter(file => !file.startsWith("files/") &&
    !/^(ru\/)?(people|nir|materials\/blog\/blogpost)\/index.html$/.test(file));
  assert(migrated.length >= 296);
  for (const file of migrated) {
    const output = readFileSync("dist/" + file,"utf8");
    assert(output.includes(editor), "Missing Astro output for " + file);
    if (production) {
      assert(!output.includes("data-local-root="), file);
      assert(!output.includes("refactor/website/"), file);
    }
    for (const [,action,branch] of output.matchAll(/href="https:\/\/github\.com\/intsystems\/intsystems\.github\.io\/(edit|new)\/([^"]+)"/g)) {
      assert(branch.startsWith(production ? "main/" : "refactor/website/"), file+" → "+action+"/"+branch);
    }
    assert.equal(output.match(/<h1[ >]/g)?.length,1,file);
    for (const [,url] of output.matchAll(/(?:href|src)="([^"]+)"/g)) {
      if (url.startsWith(editor)) {
        const path = url.slice(editor.length);
        assert(/^(content\/|_data\/(courses\/|conferences.yml|research_topics.yml))/.test(path) && existsSync(path),file + " → " + path);
      }
      if (!/^(?:[a-z][a-z0-9+.-]*:|\/\/|#)/i.test(url)) {
        const target = decodeURI(new URL(url,"https://intsystems.github.io/"+file).pathname);
        assert(existsSync("dist" + target),file + " → " + target);
      }
    }
  }
});

test("An untranslated profile edits its actual biography", () => {
  const id = "volodkevich_aa";
  for (const base of ["","ru/"]) assert(html(base+"people/"+id).includes(editor+"content/people/"+id+".md"));
});

test("The active schedule lists the Deep Learning team in both languages", () => {
  for (const base of ["","ru/"]) {
    const profile = base+"people/kiselev_ns";
    for (const route of ["education","course/deep_learning"]) {
      assert(html(base+route).includes('href="/'+profile+'/"'));
    }
    assert(html(profile).includes('href="/'+base+'course/deep_learning/"'));
  }
});

test("The pencil uses Markdown profiles and never routes to an intermediate form", () => {
  for (const base of ["","ru/"]) {
    for (const path of ["students/add","students/update","students/import","instructors/update","materials/nir/submit","materials/thesis/submit"]) {
      assert(!existsSync("dist/"+base+path+"/index.html"),path);
    }
    const profile = html(base+"people/kiselev_ns");
    assert(profile.includes(editor+"content/people/kiselev_ns.md"));
    assert.equal(profile.includes(editor+"content/people/kiselev_ns.ru.md"),!!base);
    assert(html(base+"course/deep_learning").includes(editor+"content/courses/deep_learning/index.md"));
  }
});
