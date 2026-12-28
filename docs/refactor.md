# Website migration preview

The refactor branch builds a local Astro preview in `dist/`.
The production workflow still deploys Jekyll.
Keep the Jekyll sources intact until the replacement passes the migration checks.

## Run locally

Use Node 24, Ruby 3.3 with Bundler, and `uv` for the course material fetcher.
Run these commands at the repository root.

```sh
npm ci
bundle install
uv run --python 3.12 --with pyyaml --with nbconvert scripts/fetch_course_files.py
npm run build
npm run preview
```

Astro builds the pages, redirects and Atom feeds directly from the repository.
The postbuild step copies static files, generates the two sitemaps and compiles Sass with the existing Ruby SassC gem.
It reuses the stylesheet while its sources are unchanged.
Open the localhost URL printed by the server.
After editing content, run `npm run build` in another terminal and reload the page.

## Verify changes

Run the checks against a fresh build.
Install Chromium once for the browser tests.

```sh
npm run build
npm test
npx playwright install chromium
npm run test:flow
```

For migration comparisons, run `bundle exec jekyll build` to populate `_site/`, then `npm test` and `npm run compare`.
The preview does not read `_site/` during the build.

## Edit the preview

Use the [content guide] to create profiles, assign instructors, and submit research.
Default builds point the pencil at `refactor/website` once that branch is published.
A build with `SITE_TARGET=production` targets `main` and rejects `LOCAL_EDITOR=1`.
To open files in VS Code locally, run `LOCAL_EDITOR=1 npm run build` and use the localhost preview.
The local build embeds the worktree path in HTML.
Run `npm run build` again before sharing the output.

## Import a cohort

Prepare a UTF-8 CSV or TSV file with one student per line and one program and admission semester per file.
Use this column order and supply at least the two names.
The Russian name starts with the surname and the English name ends with it.

```csv
name_ru,name_en,supervisor,topic,github,openreview
Иванов Иван Иванович,Ivan Ivanov,grabovoy_av,,ivanov,~Ivan_Ivanov1
```

Generate and inspect the patch from the repository root.
Keep the roster and patch outside the checkout so they stay out of pull requests.
Choose a fresh output filename.

```sh
npm run --silent import-cohort -- master spring_2027 ../cohort.csv > ../cohort.patch
git apply --stat ../cohort.patch
git apply --check ../cohort.patch
git apply ../cohort.patch
npm run build
npm test
```

The importer checks names, generated IDs, GitHub usernames and OpenReview IDs against the registry and earlier rows.
Resolve possible duplicates before you apply the patch.
If names coincide, add the distinct profiles manually with different IDs.

## Check a pull request

The preview workflow builds Jekyll and Astro for pull requests to `main` and `refactor/website`.
It checks the registry, routes, local links in pages and guides, and sitemaps.
It tests the source templates in a temporary copy.
Pull requests to `main` exercise production edit links.
Download the `website-preview` artifact to inspect the built site before merging.
The workflow has read-only repository access and no deployment step.
Run `npm run compare` separately to compare a migration with the old site.
Intentional content changes can differ from the old rendering.

## Reproduce the original imports

Run the importers from the root of a disposable copy with the Jekyll inputs and no `content/` directory.
Use the cohort importer above for new students.

```sh
bundle exec jekyll build
ruby tools/migration/import.rb
ruby tools/migration/import-research.rb
```

These scripts cover people, courses, the schedule, the education introduction, and the two research archives.

`tools/migration/import.rb` imports the old records once and refuses to overwrite a populated content directory.
The importer keeps directory membership and historical labels for instructors with incomplete records.
The old course roster supplies the initial team for every scheduled offering.
Courses without a scheduled semester keep their undated roster.
Existing portraits stay under `images/people/`.

After `bundle exec jekyll build`, `tools/migration/import-research.rb` reads the rendered tables and creates `content/research/`.
It keeps published labels, link order, and historical names.
The Fall 2026 import includes 12 spelling matches listed in the importer.
Older entries without a clear identity retain their original name until reconciliation.
The map reader uses the structured files and preserves the existing map keys.
New map entries still require topic tags and a separate map build.

## Before switching production

Follow the [release guide] to check the latest deployment, confirm teaching teams, verify downstream readers, and rehearse rollback.
Track [historical recovery] separately and keep the original sources.

The browser comparison covers both languages at 390 and 1280 pixels.
It hides the new pencil during comparison on pages that previously lacked one and tests the control separately.
It applies the approved PhD label to the Russian baseline before comparing the instructor directory.
Inspect any differences in `.astro/comparison/`.

[content guide]: ../content/README.md
[release guide]: release.md
[historical recovery]: backlog.md#historical-records
