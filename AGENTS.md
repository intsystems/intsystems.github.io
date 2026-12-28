# Intelligent Systems Department website

## Choose the target

On `refactor/website`, use the [editing guide] for Astro content and the [setup guide] for local checks.
The deployed site on `main` still uses Jekyll.
For production edits, read and follow the [Jekyll reference] before changing the legacy sources.
Keep both sets of sources through the migration.
For deployment changes, follow the [release guide].
Keep the checked-in Jekyll selection until the separate activation review.

## Edit the preview

Use the same Markdown and YAML files as contributors.
Choose the relevant repository skill for the task.

| Task | Skill |
| --- | --- |
| Profiles, supervisors, degree history, or cohort imports | [department-people] |
| NIR reports, theses, or archive corrections | [department-research] |
| Courses, teaching teams, timetables, or admission dates | [department-teaching] |
| Page copy, translations, or blog posts | [department-publishing] |

Check [the schema] for accepted fields and [the registry] for enrollment and degree rules.
Preserve person IDs, published URLs, past semesters, original images, and historical records.
Keep private student information out of public files.

The [router] and page components pass source paths to [the pencil].
An edit must open the file that supplied the displayed content, including when a translation falls back to another language.
Creation links use [the shared templates].

Keep generated output in `dist/`, `_site/`, and `.astro/` out of edits.
The scripts under `tools/migration/` reconstruct the original import in an empty workspace.
Routine edits go directly in `content/`.

## Verify

Run `npm run build && npm test` from the repository root.
Check affected pages and edit destinations in English and Russian.
Run `npm run test:flow` after changing templates, editing controls, or registry behavior.
For shared styles, assets, configuration, or data, rebuild Jekyll with `bundle exec jekyll build` before testing.
Use `npm run compare` to investigate visual differences against that build.

[editing guide]: content/README.md
[setup guide]: docs/refactor.md
[release guide]: docs/release.md
[Jekyll reference]: docs/jekyll.md
[department-people]: .agents/skills/department-people/SKILL.md
[department-research]: .agents/skills/department-research/SKILL.md
[department-teaching]: .agents/skills/department-teaching/SKILL.md
[department-publishing]: .agents/skills/department-publishing/SKILL.md
[the schema]: src/content.config.ts
[the registry]: src/lib/registry.ts
[router]: src/pages/%5B...path%5D.astro
[the pencil]: src/components/Edit.astro
[the shared templates]: content/templates/
