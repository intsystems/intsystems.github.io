import {articleBody,posts,timestamp} from "../lib/blog";
import {config} from "../lib/site";

const escape = (s:string) => s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");

export function getStaticPaths() {
  return ["feed/blog","feed","ru/feed/blog","ru/feed"].map(feed => ({params:{feed}}));
}

export async function GET({params}) {
  const feed = config.url+"/"+params.feed+".xml";
  const latest = posts.map(p => p.data.updated ?? p.data.date).sort().at(-1)!;
  const entries = await Promise.all(posts.map(async ({id,data,body}) => {
    const url = config.url+"/materials/blog/"+id;
    // Keep the entry IDs that subscribers received from Jekyll.
    const entryId = params.feed === "ru/feed/blog" ? config.url+"/ru/materials/blog/"+id : url;
    return `<entry xml:lang="en">
      <title>${escape(data.title)}</title>
      <link rel="alternate" href="${url}/"/>
      <published>${timestamp(data.date)}</published><updated>${timestamp(data.updated ?? data.date)}</updated>
      <id>${entryId}</id>
      ${data.authors.map(name => "<author><name>"+escape(name)+"</name></author>").join("")}
      <summary>${escape(data.summary)}</summary>
      <content type="html" xml:base="${url}/">${escape(await articleBody(body!))}</content>
    </entry>`;
  }));
  return new Response(`<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xml:lang="en">
  <title>${escape(config.title)} | Blogs</title>
  <subtitle>${escape(config.description)}</subtitle>
  <link rel="self" href="${feed}"/>
  <link rel="alternate" href="${config.url}/"/>
  <updated>${timestamp(latest)}</updated>
  <id>${feed}</id>
  ${entries.join("\n")}
</feed>`,{headers:{"Content-Type":"application/atom+xml; charset=utf-8"}});
}
