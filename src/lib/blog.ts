import {readFile} from "node:fs/promises";
import {imageMetadata} from "astro/assets/utils";
import {config,today} from "./site";
import {getCollection} from "astro:content";
import {createSatteriMarkdownProcessor} from "@astrojs/markdown-satteri";

const markdown = await createSatteriMarkdownProcessor({
  features:{math:true},syntaxHighlight:false,
  hastPlugins:[{
    name:"article-figures",
    element:{
      filter:["img"],
      async visit(node,ctx) {
        const src = node.properties?.src;
        if (typeof src !== "string" || !src.startsWith("/images/blog/")) return;
        const path = decodeURIComponent(new URL(src,config.url).pathname);
        if (!path.startsWith("/images/blog/") || path.split("/").includes("..")) throw Error("Invalid figure path "+src);
        if (ctx.data.hasFigure) ctx.setProperty(node,"loading","lazy");
        ctx.data.hasFigure = true;
        const {width,height} = await imageMetadata(await readFile(path.slice(1)),path);
        ctx.setProperty(node,"width",width);
        ctx.setProperty(node,"height",height);
      },
    },
  }],
});
export const posts = (await getCollection("blog")).sort((a,b) =>
  b.data.date.localeCompare(a.data.date) || (a.data.order ?? Infinity) - (b.data.order ?? Infinity) || b.id.localeCompare(a.id));

for (const post of posts) {
  const {date,updated} = post.data;
  if (date > today || (updated && (updated < date || updated > today))) {
    throw Error(post.filePath+": publication and revision dates must be in order and cannot be in the future.");
  }
  if (!/^[a-z0-9-]+$/.test(post.id) || !post.body?.trim()) throw Error(post.filePath+": use a lowercase slug with hyphens and add the article body.");
}

export function timestamp(date:string) {
  return date+"T00:00:00+03:00";
}

export function blogDate(date:string,day=false) {
  return new Date(date).toLocaleDateString("en-US",{timeZone:"UTC",year:"numeric",month:"long",day:day ? "2-digit" : undefined});
}

// Both language views and the four feeds use the same rendered article.
const bodies = new Map<string,Promise<string>>();
export function articleBody(source:string) {
  if (!bodies.has(source)) bodies.set(source, renderArticle(source));
  return bodies.get(source)!;
}

async function renderArticle(source:string) {
  // Keep single-line display equations on their own lines for the Markdown math parser.
  const body = source.replace(/^([ \t]*)\$\$(.+?)\$\$[ \t]*$/gm,(_,space,tex) => space+"$$\n"+space+tex+"\n"+space+"$$");
  const {code} = await markdown.render(body);
  return code
    .replace(/<code class="language-math math-inline">([\s\S]*?)<\/code>/g,(_,tex) => "\\("+tex+"\\)")
    .replace(/<pre><code class="language-math math-display">([\s\S]*?)<\/code><\/pre>/g,(_,tex) => "\\["+tex+"\\]");
}
