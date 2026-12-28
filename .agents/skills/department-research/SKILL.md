---
name: department-research
description: Add or correct NIR reports, theses, and historical research entries in the department’s Astro preview. Use for student, supervisor, semester, and project link changes in the archives.
---

# Update a research record

Find the student and supervisors in [people].
Check the student’s enrollment for the report semester or either semester of the thesis year.
Search the archive by name as well as ID because historical entries may use other filenames.

Edit an existing entry in place.
For a new entry, copy the [report] or [thesis] template under `content/research/`.
Use `reports/<semester>/<id>.yml` or `theses/<year>/<id>.yml`.
The filename stem must match `student`.
Supply distinct supervisor IDs and the confirmed URLs.
Only a PhD report needs an explicit year of study.

Reserve `order` for imported rows.
It bypasses enrollment checks.
Keep historical labels, link order, and uncertain identities intact unless the correction resolves them.
The [research map] has a separate generation step.
Leave generated YAML to the generator.

Run `npm run build && npm test`.
Check the entry, links, and pencil destination on both language versions of the archive.
Resolve enrollment errors against the source records before changing any program dates.

[people]: ../../../content/people/
[report]: ../../../content/templates/report.yml
[thesis]: ../../../content/templates/thesis.yml
[research map]: ../../../scripts/build_research_map.py
