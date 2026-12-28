import assert from "node:assert/strict";
import {readFileSync, readdirSync, statSync} from "node:fs";
import {join, resolve} from "node:path";

const baseline = process.argv[2];
if (!baseline || resolve(baseline) === resolve("dist")) {
  throw Error("Pass the directory of the previous Pages artifact.");
}
const read = (root, path) => readFileSync(join(root, path), "utf8");
const files = root => readdirSync(root, {recursive:true}).filter(path => statSync(join(root, path)).isFile());
const feeds = ["feed.xml", "feed/blog.xml", "ru/feed.xml", "ru/feed/blog.xml"];
const ids = xml => Array.from(xml.matchAll(/<id>([^<]+)<\/id>/g), match => match[1]);
const canonical = html => html.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
const redirect = html => html.match(/http-equiv="refresh" content="([^"]+)"/)?.[1];
const old = files(baseline);
const current = new Set(files("dist"));

for (const path of ["index.html", "ru/index.html", "404.html", "sitemap.xml", "ru/sitemap.xml", ...feeds]) {
  assert(old.includes(path), "Incomplete Pages baseline, missing "+path);
}

// The old Jekyll build copied maintenance scripts into both public trees.
const missing = old.filter(path => !current.has(path) &&
  !/^(ru\/)?scripts\/(build_research_map|fetch_course_files|update_data)\.py$/.test(path));
assert.deepEqual(missing, [], "Missing published files: "+missing.join(", "));

for (const file of feeds) {
  const before = ids(read(baseline, file));
  const after = ids(read("dist", file));
  assert(before.length && before[0] === after[0], file+" changed feed ID");
  for (const id of before) assert(after.includes(id), file+" lost "+id);
}

let routes = 0;
for (const file of current) {
  if (file.startsWith("files/") || !/(^|\/)index\.html$/.test(file)) continue;
  const html = read("dist", file);
  assert(!html.includes("data-local-root="), file+" contains a local checkout path. Unset LOCAL_EDITOR and rebuild.");
  assert(!html.includes("refactor/website/"), file+" targets the preview branch. Rebuild with SITE_TARGET=production.");
  if (!redirect(html)) {
    assert(html.includes("https://github.com/intsystems/intsystems.github.io/edit/main/"), file+" needs production edit links");
  }
  if (!old.includes(file)) continue;
  const previous = read(baseline, file);
  assert.equal(redirect(html), redirect(previous), file+" changed redirect");
  if (!redirect(previous)) {
    assert(canonical(previous) && canonical(previous) === canonical(html), file+" changed canonical URL");
  }
  routes++;
}
console.log("Verified "+routes+" existing routes, "+feeds.length+" feeds, and the published file inventory.");
