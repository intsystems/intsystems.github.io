---
name: department-publishing
description: Edit or translate department pages and publish English blog content in the Astro preview. Use for page copy, article metadata, images, and Markdown.
---

# Edit a page or article

Find the file shown by the pencil.
For [ordinary pages], check which of `en.md` and `ru.md` supplies the text.
Create the missing sibling for a translation and preserve the original.
Keep section markers such as `<!-- admission dates -->`, `<!-- deadlines -->`, and `[years]` intact.
The blog introduction lives in `content/pages/blog/`.
Research introductions live in `content/research/reports/` and `content/research/theses/`.

Use [the post template] for new [articles].
Keep published filenames and heading anchors stable.
Use a lowercase hyphenated slug for a new post and place original images under `images/blog/<slug>/`.
Keep author display names, publication date, and summary in the front matter.
Start headings at `##` and follow [the math examples] for equations.
Both indexes link to one English article.

Run `npm run build && npm test`.
Check the affected pages and pencil targets in both languages.
For a new article, verify the canonical URL, cover image, and entry in `dist/feed/blog.xml`.

[ordinary pages]: ../../../content/pages/
[the post template]: ../../../content/templates/post.md
[articles]: ../../../content/blog/
[the math examples]: ../../../content/README.md#blog-and-materials
