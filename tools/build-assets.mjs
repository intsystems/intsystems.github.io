import {execFileSync} from "node:child_process";
import {cpSync,existsSync,globSync,readFileSync,statSync,writeFileSync} from "node:fs";
import {basename} from "node:path";
import {parse} from "yaml";

const read = file => readFileSync(file,"utf8");
const {url} = parse(read("_config.yml"));
const css = ".astro/style.css";
const sources = ["tools/styles.rb","style.scss",...globSync("_sass/**/*.scss")];
if (!existsSync(css) || sources.some(file => statSync(file).mtimeMs > statSync(css).mtimeMs)) {
  execFileSync("bundle",["exec","ruby","tools/styles.rb"],{stdio:"inherit"});
}
for (const name of ["images","fonts","javascript","favicon.ico","files/courses"]) {
  if (name === "files/courses" && !existsSync(name)) continue;
  cpSync(name,"dist/"+name,{recursive:true,filter:path => !basename(path).startsWith(".")});
}

const pages = globSync("**/index.html",{cwd:"dist"}).filter(p => !p.startsWith("files/")).sort();
for (const prefix of ["","ru/"]) {
  const dir = "dist/"+prefix;
  cpSync(css,dir+"style.css");
  cpSync("robots.txt",dir+"robots.txt");
  if (prefix) cpSync("dist/404.html",dir+"404.html");
  const entries = [];
  for (const page of pages) {
    if (page.startsWith("ru/") !== Boolean(prefix)) continue;
    const html = read("dist/"+page);
    const canonical = html.match(/<link rel="canonical" href="([^"]+)"/)?.[1];
    if (!canonical) throw Error(page+": missing canonical URL");
    if (canonical !== url+"/"+page.slice(0,-10)) continue;
    const modified = html.match(/<meta property="article:modified_time" content="([^"]+)"/)?.[1]
      ?? html.match(/<meta property="article:published_time" content="([^"]+)"/)?.[1];
    entries.push("<url><loc>"+canonical+"</loc>"+(modified ? "<lastmod>"+modified+"</lastmod>" : "")+"</url>");
  }
  if (!prefix) for (const file of globSync("images/*.pdf",{cwd:"dist"}).sort()) {
    entries.push("<url><loc>"+url+"/"+encodeURI(file)+"</loc></url>");
  }
  writeFileSync(dir+"sitemap.xml",[
    '<?xml version="1.0" encoding="UTF-8"?>','<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...entries,"</urlset>","",
  ].join("\n"));
}
