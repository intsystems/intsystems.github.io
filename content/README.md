# Editing the department website

Click the pencil on a page to open its source.
If the page has several sources, choose the section, person, or semester.
Search long lists by name, ID, or year.
Use **＋** to start a new file from a [template].
In the local VS Code preview, use **Save As** to save a copy under the path in the template comment.
For GitHub, replace the placeholders in the proposed filename and edit the prefilled text.
Submit your change as a pull request to `main`.
If a check fails, open its log and look for the file path and line number.

The table uses paths relative to `content/`.

| Change | Source in this directory |
| --- | --- |
| Homepage text and photos | [pages/home/]`en.md` or `ru.md` |
| People on the homepage | [pages/home/featured.yml] |
| Admissions | [pages/admission/]`en.md` or `ru.md` |
| Blog article | [blog/]`<slug>.md` |
| Material pages | [pages/]`<page>/en.md` or `ru.md` |
| Student, instructor, or supervisor | [people/]`<id>.md` |
| Course description and details | [courses/]`<course>/index.md` |
| Semester teaching team | `courses/<course>/offerings/<semester>.yml` |
| Weekly course materials and homework | [../_data/courses/]`<course>.yml` |
| Classes, deadlines, and admission dates | [schedule/]`<semester>.yml` |
| Schedule introduction | [pages/education/]`en.md` or `ru.md` |
| Research report | [research/reports/]`<semester>/<id>.yml` |
| Thesis | [research/theses/]`<year>/<id>.yml` |

## Translations

For a page with only one language, the pencil opens the file you are reading.
To add the other language, create `en.md` or `ru.md` in the same page folder.
Keep the original file and any markers for generated sections.
Check both language versions after your edit.

## People

Search [people] first, including previous names, alumni, and external supervisors.
Keep the same ID when someone changes their name, graduates, or starts teaching.
For a new person, copy the [student] or [instructor] template to `people/lastname_ii.md` and replace `lastname_ii` with a unique ID.
For example, the ID `testov_ip` gives the filename `people/testov_ip.md`.
Fill in the available names and remove any unused blank language field.
For instructors, enter the first year of the appointment under `affiliations`.
For students, enter the program level and the first semester at the department, such as `fall_2026`.
Use the supervisor’s filename without `.md` in `supervisors`.
An external supervisor can have just a name.
For a whole class, see [Import a cohort].

Student records are public.
Keep grades, private contacts, and employment details out of them.
Put the biography below the closing `---` in English or Russian.
If both versions exist, put the translation in `lastname_ii.ru.md` or `lastname_ii.en.md` without repeating the metadata.
The main file supplies the text when a translation is missing.

To record graduation, add `end` and `outcome: graduated` to the current program.
Use `transferred` for a transfer or `left` for a departure without graduation.
Append a new entry for the next program and keep the previous supervisors.

```yaml
education:
  - level: bachelor
    start: fall_2025
    end: spring_2027
    outcome: graduated
    supervisors: [grabovoy_av]
  - level: master
    start: fall_2027
```

The last semester still counts toward the program.
Set `start_course` only when the first year at the department differs from the default of 3 for bachelor’s students, 5 for master’s students, or 1 for PhD students.

Record an awarded degree separately from PhD enrollment.
Use `phd` for PhD and `dsc` for Doctor of Science.
Keep previous degrees and appointments.

```yaml
degrees:
  - degree: phd
    year: 2034
affiliations:
  - role: faculty
    start: 2032
```

## Courses and schedules

Copy the [course template] for a new course.
Add a translation as `ru.md` or `en.md` alongside the main file.
For a scheduled course, list person IDs under `lecturers`, `organizers`, `instructors`, or `assistants` in the [semester file].
Once a course has semester files, each scheduled semester needs its own file.
The schedule uses that semester’s team.
In course Markdown, use `[grades sheet](#grades-sheet)` to read the `grades` URL from `_data/courses/<course>.yml`.
Changing that URL updates both languages.
Course and profile pages use the latest team up to the current semester, or the earliest upcoming team for a new course.

For a new semester, copy the [spring schedule] to `schedule/fall_YYYY.yml` or `schedule/spring_YYYY.yml`.
Update the dates, groups, and course IDs.
End the previous semester the day before this one starts.
Use `draft: true` while the schedule is preliminary.
Set `featured: true` to show the term first without changing anyone’s current year of study.

The schedule publishes key dates as calendar subscriptions in both languages.
Keep each event’s `id` stable when changing its date or title and increase `revision` from its default of zero.
Use `time: "13:00"` for Moscow time or omit it for an all-day event.
For an all-day range, `date_end` includes the last day.
Use `groups: ["4", "6"]` to target study years or `groups: ["phd"]` for doctoral students.
Omit `groups` to include everyone.
To cancel an event, keep the entry, set `cancelled: true`, and increase `revision`.
A draft semester marks events as tentative.

## Research reports and theses

1. Find your profile in [people] and copy its ID.
2. On the research page, click the pencil and search for your name and period.
   Edit your existing entry if you find it.
3. For a new [report] or [thesis], choose **＋** for the semester or year.
   If the period is missing, copy the template directly to the appropriate folder.
   Replace `lastname_ii` in both the filename and the `student` field.
4. Fill in the level, title, supervisor IDs, and links.
   A report needs at least one link.
   A thesis needs links to the project, paper, and slides.

For example, a student with ID `testov_ip` submits a report in `research/reports/spring_2027/testov_ip.yml` and a thesis in `research/theses/2027/testov_ip.yml`.
Only PhD reports require a manual `year`.
The build calculates the other years from the student’s profile.
If you see “No matching enrollment”, check the selected period and level against the program dates in your profile.

Run `node tools/review-data.mjs --queue` at the repository root to list historical records without a profile ID.
Check the full name, project links, period, and supervisor before adding `student`.
Keep the imported filename, `order`, original name, and links.
Leave ambiguous matches for the department to verify.

## Blog and materials

Copy the [post template] into [blog] and use a lowercase filename with hyphens.
The filename becomes the public URL.
Keep it stable after publication.
Keep the original publication `date` in `YYYY-MM-DD` format.
When a revision changes a result, derivation, or explanation, set `updated` to the revision date in the same format.
The build rejects future dates and revisions earlier than publication.
Write a short `summary` for the blog card and search preview.
Start headings at `##` and put images in `images/blog/<slug>/` at the repository root.
Use the brackets in `![alternative text](/images/blog/<slug>/figure.png)` to describe the comparison or result shown in each figure.
Use `$...$` for inline math and put `$$` on separate lines around display math.
Both indexes link to the original English post.

## Shared dates and research data

Edit admission dates once in the semester schedule.
Add `tag: admission` to an event to show it on the admission page until the end of that day.
Keep the `<!-- admission dates -->` marker where the list belongs.
The conference calendar reads [conference data] at `<!-- deadlines -->`.
The research map uses [research topics] and the [map generator].

## Gotchas

- **Imported records follow different rules.**
  Start new entries from a template.
  The `order` field in imported records preserves the old tables and skips enrollment checks.
  Preserve the original supervisors and titles when editing historical records.
- **Quote YAML text containing a colon followed by a space.**
  For example, write `title: "Forecasting: a survey"`.
- **Astro publishes the files in `content/`.**
  Check the [downstream readers] if a change also affects the department’s media tools.
  See the [preview guide] for local builds, checks, and cohort imports.

[template]: templates/
[pages/home/]: pages/home/
[pages/home/featured.yml]: pages/home/featured.yml
[pages/admission/]: pages/admission/
[blog/]: blog/
[pages/]: pages/
[people/]: people/
[courses/]: courses/
[../_data/courses/]: ../_data/courses/
[schedule/]: schedule/
[pages/education/]: pages/education/
[research/reports/]: research/reports/
[research/theses/]: research/theses/
[people]: people/
[student]: templates/student.md
[instructor]: templates/instructor.md
[Import a cohort]: ../docs/refactor.md#import-a-cohort
[course template]: templates/course.md
[semester file]: courses/deep_learning/offerings/fall_2026.yml
[spring schedule]: schedule/spring_2027.yml
[report]: templates/report.yml
[thesis]: templates/thesis.yml
[post template]: templates/post.md
[blog]: blog/
[conference data]: ../_data/conferences.yml
[research topics]: ../_data/research_topics.yml
[map generator]: ../scripts/build_research_map.py
[preview guide]: ../docs/refactor.md
[downstream readers]: ../docs/release.md#downstream-readers
