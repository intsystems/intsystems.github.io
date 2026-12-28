import assert from "node:assert/strict";
import {existsSync, globSync, readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import test from "node:test";
import {createSatteriMarkdownProcessor} from "@astrojs/markdown-satteri";

test("Contributor guides and repository skills link to existing files and sections", async () => {
  const markdown = await createSatteriMarkdownProcessor({syntaxHighlight:false});
  const files = ["README.md", "AGENTS.md", "content/README.md", ...globSync("docs/*.md"), ...globSync(".agents/skills/*/SKILL.md")];
  const pages = new Map();
  for (const file of files) {
    const {code} = await markdown.render(readFileSync(file, "utf8"));
    pages.set(file, code);
  }
  for (const [file, html] of pages) {
    for (const [, href] of html.matchAll(/<a [^>]*href="([^"]+)"/g)) {
      if (/^(?:[a-z]+:|\/\/)/i.test(href)) continue;
      const [path, anchor] = decodeURI(href).split("#");
      const target = path ? join(dirname(file), path) : file;
      assert(existsSync(target), file + " → " + href);
      if (anchor && pages.has(target)) {
        assert(pages.get(target).includes('id="' + anchor + '"'), file + " → " + href);
      }
    }
  }
});
