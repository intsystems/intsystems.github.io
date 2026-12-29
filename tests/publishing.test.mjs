import assert from "node:assert/strict";
import {existsSync,readFileSync,readdirSync} from "node:fs";
import test from "node:test";
import {parse} from "yaml";

const read = file => readFileSync(file,"utf8");
const posts = readdirSync("content/blog").filter(file => file.endsWith(".md")).map(file => file.slice(0,-3));
const origin = "https://intsystems.github.io";
const readPage = path => read("dist/"+path+"/index.html");

test("Every article has one canonical URL, matching source, cover metadata and structured data", () => {
  for (const id of posts) for (const base of ["","ru/"]) {
    const path = "materials/blog/"+id;
    const page = readPage(base+path);
    const url = origin+"/"+path+"/";
    assert(page.includes('data-file="content/blog/'+id+'.md"'),id);
    assert(page.includes('property="og:url" content="'+url+'"'),id);
    assert(page.includes('id="MathJax-script"'),id);
    assert.equal(page.includes('src="/javascript/mermaid_init.js"'),page.includes('class="language-mermaid"'),id);
    const records = Array.from(page.matchAll(/<script type="application\/ld\+json">([^<]+)<\/script>/g),m => JSON.parse(m[1]));
    const post = records.find(r => r["@type"] === "BlogPosting");
    assert.equal(post.url,url);
    assert.equal(records.filter(r => r["@type"] === "BlogPosting").length,1,id);
    assert(!page.includes('itemtype="https://schema.org/BlogPosting"'),id);
    const data = parse(read("content/blog/"+id+".md").split(/^---\s*$/m)[1]);
    assert.deepEqual(post.author.map(a => a.name),data.authors,id);
    const published = data.date+"T00:00:00+03:00";
    const modified = data.updated && data.updated+"T00:00:00+03:00";
    assert.equal(post.datePublished,published,id);
    assert.equal(post.dateModified,modified,id);
    assert(read("dist/sitemap.xml").includes("<loc>"+url+"</loc><lastmod>"+(modified ?? published)+"</lastmod>"),id);
    const figures = [...page.matchAll(/<img src="\/images\/blog\/[^>]+>/g)];
    for (const [i,[tag]] of figures.entries()) {
      assert.match(tag,/ width="[1-9]\d*"/,id);
      assert.match(tag,/ height="[1-9]\d*"/,id);
      assert.equal(tag.includes('loading="lazy"'),i > 0,id);
      if (/alt="(?:|alt text|Placeholder:[^"]*)"/i.test(tag)) console.warn("Review figure text in "+id,tag);
    }
    assert(post.headline && post.author.length && post.description && post.datePublished);
    assert(existsSync("dist"+new URL(post.image).pathname),id);
    assert.deepEqual(records.find(r => r["@type"] === "BreadcrumbList").itemListElement.map(item => item.item),
      [origin+"/",origin+"/materials/blog/",url]);
  }
});

test("The Atom feed includes each canonical article once", () => {
  for (const file of ["feed/blog.xml","ru/feed/blog.xml","feed.xml","ru/feed.xml"]) {
    const xml = read("dist/"+file);
    assert(xml.includes('rel="self" href="'+origin+"/"+file+'"'));
    const entries = Array.from(xml.matchAll(/<entry .*?<\/entry>/gs), m => m[0]);
    const dates = entries.map(entry => entry.match(/<updated>([^<]+)<\/updated>/)[1]);
    assert.equal(xml.match(/<updated>([^<]+)<\/updated>/)[1],dates.sort().at(-1),file);
    const links = entries.map(entry => entry.match(/<link rel="alternate" href="([^"]+)"/)[1]);
    assert.deepEqual(links.sort(),posts.map(id => origin+"/materials/blog/"+id+"/").sort());
    const ids = entries.map(entry => entry.match(/<id>(.*?)<\/id>/)[1]);
    const prefix = file === "ru/feed/blog.xml" ? "/ru" : "";
    assert.deepEqual(ids.sort(), posts.map(id => origin+prefix+"/materials/blog/"+id).sort());
    if (existsSync("_site/"+file)) {
      for (const [,id] of read("_site/"+file).matchAll(/<entry .*?<id>(.*?)<\/id>/gs)) {
        assert(ids.includes(id), file+" lost "+id);
      }
    }
  }
});

test("The article migration keeps existing heading anchors and each TeX expression", {skip:!existsSync("_site/index.html")}, () => {
  const clean = s => s.replace(/\s+/g,"");
  for (const id of posts) {
    const path = "materials/blog/"+id+"/index.html";
    if (!existsSync("_site/"+path)) continue;
    const page = read("dist/"+path);
    const previous = read("_site/"+path);
    for (const [,anchor] of previous.matchAll(/<h[1-6] id="([^"]+)"/g)) assert(page.includes('id="'+anchor+'"'),id+"#"+anchor);
    const source = read("content/blog/"+id+".md");
    const expressions = Array.from(source.matchAll(/(\$\$?)(.+?)\1/gs),m => clean(m[2]));
    const body = page.split('class="blog-post__content">')[1].split("</article>")[0];
    const rendered = Array.from(body.matchAll(/\\(?:\[|\()(.+?)\\(?:\]|\))/gs),m =>
      clean(m[1].replaceAll("&lt;","<").replaceAll("&gt;",">").replaceAll("&amp;","&").replaceAll("&#39;","'").replaceAll("&quot;",'"')));
    assert.deepEqual(rendered,expressions,id);
  }
});

test("Admission and the schedule share dated sources", () => {
  for (const prefix of ["","ru/"]) {
    const page = readPage(prefix+"admission");
    assert(page.includes('data-file="content/pages/admission/'+(prefix?"ru":"en")+'.md"'));
    for (const [,file] of page.matchAll(/data-file="(content\/schedule\/[^"]+)"/g)) {
      assert(readPage(prefix+"education").includes('data-file="'+file+'"'));
    }
  }
});

test("Student pages keep unresolved placeholders visible and flag new ones", () => {
  for (const base of ["","ru/"]) for (const [path,limit] of [
    ["materials/nir-credit",4],["course/bayesian_model_selection",3],["education",0],
    ["materials/nir",0],["materials/thesis",0],["students",0],
  ]) {
    const page = readPage(base+path);
    const count = page.match(/class="todo"/g)?.length ?? 0;
    assert(count <= limit,base+path+" has "+count+" placeholders");
    assert.equal(page.match(/TODO:/g)?.length ?? 0,count);
  }
});
