import {getCollection} from "astro:content";
import {createSatteriMarkdownProcessor} from "@astrojs/markdown-satteri";

const markdown = await createSatteriMarkdownProcessor({features:{math:true},syntaxHighlight:false});
export const posts = (await getCollection("blog")).sort((a,b) =>
  b.data.date.localeCompare(a.data.date) || (a.data.order ?? Infinity) - (b.data.order ?? Infinity) || b.id.localeCompare(a.id));

for (const post of posts) {
  if (!/^[a-z0-9-]+$/.test(post.id) || !post.body?.trim()) throw Error(post.filePath+": use a lowercase slug with hyphens and add the article body.");
}

export function blogDate(date:string,day=false) {
  return new Date(date).toLocaleDateString("en-US",{timeZone:"UTC",year:"numeric",month:"long",day:day ? "2-digit" : undefined});
}

export async function articleBody(source:string) {
  // Keep single-line display equations on their own lines for the Markdown math parser.
  const body = source.replace(/^([ \t]*)\$\$(.+?)\$\$[ \t]*$/gm,(_,space,tex) => space+"$$\n"+space+tex+"\n"+space+"$$");
  const {code} = await markdown.render(body);
  return code
    .replace(/<code class="language-math math-inline">([\s\S]*?)<\/code>/g,(_,tex) => "\\("+tex+"\\)")
    .replace(/<pre><code class="language-math math-display">([\s\S]*?)<\/code><\/pre>/g,(_,tex) => "\\["+tex+"\\]");
}
