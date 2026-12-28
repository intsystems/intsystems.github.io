---
name: department-teaching
description: Edit courses, semester teaching teams, weekly materials, class times, and admission dates in the department’s Astro preview.
---

# Update teaching information

Choose the source by what changed.
Use [the course template] for a new course and [the schedule guide] for a new term.

- Course metadata and default description live in `content/courses/<id>/index.md`.
  Preserve the translated and supplementary Markdown files in that folder.
- Assign [person IDs] in `offerings/<semester>.yml` under the course folder.
  Follow [an existing team].
  Once a course uses offerings, every scheduled semester needs one.
  Check earlier semesters before converting an undated roster.
- Weekly materials and homework live in [course data].
  Keep the course repository and fetched files intact.
- Times and events belong in [the semester schedule].
  Use the course folder name for `course_id` or `research_work` for research time.
  Keep semester boundaries inclusive and disjoint.
  Use `featured` to change display order and `draft` to label preliminary dates.
  Add `tag: admission` to share an upcoming event with the admission page.

Run `npm run build && npm test`.
Check both languages on the affected pages.
A schedule shows its own semester’s team.
Course and profile pages can still show the previous team until the new semester starts.

[the course template]: ../../../content/templates/course.md
[the schedule guide]: ../../../content/README.md#courses-and-schedules
[person IDs]: ../../../content/people/
[an existing team]: ../../../content/courses/deep_learning/offerings/fall_2026.yml
[course data]: ../../../_data/courses/
[the semester schedule]: ../../../content/schedule/
