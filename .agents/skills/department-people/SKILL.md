---
name: department-people
description: Add or update student, alumni, instructor, and supervisor profiles in the department’s Astro preview. Use for enrollment changes, graduations, degrees, appointments, and cohort imports.
---

# Update a person

Search [the registry] by name in both languages and by any supplied ORCID, GitHub, or OpenReview ID.
A former student or external supervisor may already have the required ID.
Keep the filename when names or roles change.
If two people could match, flag the ambiguity before linking their records.

Use the [student] or [instructor] template for a new profile.
A name alone can identify an external supervisor without creating a public profile page.
Keep private data out of student records.
For a cohort, follow [the patch workflow] and review possible duplicates before applying the patch.

Follow [the program example] for transitions.
Close the old program with an inclusive end semester and the confirmed outcome.
Append the next program with its own start and supervisors.
Record a PhD program under `education`, an awarded PhD or DSc under `degrees`, and an appointment under `affiliations`.
Use `phd` for PhD and `dsc` for Doctor of Science.
Do not infer a degree from a completed program.
Teaching assignments belong to the course offering.

Run `npm run build && npm test`.
Inspect the profile and affected student or instructor listings in both languages.
Check existing reports and course links after changing dates or roles.

[the registry]: ../../../content/people/
[student]: ../../../content/templates/student.md
[instructor]: ../../../content/templates/instructor.md
[the patch workflow]: ../../../docs/refactor.md#import-a-cohort
[the program example]: ../../../content/README.md#people
