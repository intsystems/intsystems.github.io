import { satteri } from "@astrojs/markdown-satteri";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://intsystems.github.io",
  markdown: { processor:satteri({features:{attributes:true}}) },
  devToolbar: { enabled: false },
});
