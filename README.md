# Intelligent Systems Department, MIPT

This branch builds the **Astro preview** of the [department website].
For a change to the live site, read the [Jekyll guide] and edit the production files on `main`.

[![License](https://badgen.net/github/license/intsystems/intsystems.github.io)](https://github.com/intsystems/intsystems.github.io/blob/main/LICENSE)
[![GitHub Contributors](https://img.shields.io/github/contributors/intsystems/intsystems.github.io)](https://github.com/intsystems/intsystems.github.io/graphs/contributors)

## Edit the preview

Anyone can propose a change.
Click the pencil on a page to find its source, or open a file below.
Use the [editing guide] for examples and the [templates] for new entries.

| I want to… | Edit an existing entry | Start a new one |
| --- | --- | --- |
| Submit a research report (NIR) | [Reports] by semester | [Report template] |
| Submit a thesis | [Theses] by year | [Thesis template] |
| Add a student, record graduation, or update a profile | [People] by ID | [Student] or [instructor] |
| Change a class time or admission date | [Schedule] by semester | [Semester example] |
| Change a course or its teaching team | [Courses] by course ID | [Course template] |
| Write a blog post | [Articles] by URL slug | [Post template] |
| Fix a page or add a translation | [Pages] by topic | [Translation guide] |

Open a pull request against `refactor/website` once the branch is on GitHub.
Check the [preview workflow] results and review the affected pages in both languages.
For a large change, ask [@kisnikser] for review.

## Local development

Follow the [setup guide] for dependencies, checks, and cohort imports.
After setup, run `npm run build && npm test`, then `npm run preview`.
See [open tasks] for the schedule and blog indexing checks.
Maintainers can rehearse the [Pages release and rollback] against the last deployed artifact.

## Gotchas

- **GitHub editing needs a published branch.**
  For a local checkout, run `LOCAL_EDITOR=1 npm run build` and open the preview on localhost to use the pencil with VS Code.
  Rebuild without this flag before sharing files because the local output includes the checkout path.
- **The two builds share some inputs.**
  Changes to images, course materials, translation dictionaries, and styles can affect both sites.
  Keep the Jekyll sources until the production switch.

[department website]: https://intsystems.github.io/
[Jekyll guide]: docs/jekyll.md
[editing guide]: content/README.md
[templates]: content/templates/
[Reports]: content/research/reports/
[Report template]: content/templates/report.yml
[Theses]: content/research/theses/
[Thesis template]: content/templates/thesis.yml
[People]: content/people/
[Student]: content/templates/student.md
[instructor]: content/templates/instructor.md
[Schedule]: content/schedule/
[Semester example]: content/schedule/spring_2027.yml
[Courses]: content/courses/
[Course template]: content/templates/course.md
[Articles]: content/blog/
[Post template]: content/templates/post.md
[Pages]: content/pages/
[Translation guide]: content/README.md#translations
[preview workflow]: .github/workflows/website-preview.yml
[@kisnikser]: https://github.com/kisnikser
[setup guide]: docs/refactor.md
[open tasks]: docs/backlog.md
[Pages release and rollback]: docs/release.md
