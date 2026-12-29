# GitHub Pages release and rollback

[The Pages workflow] selects the renderer with `PAGES_RENDERER`.
The production renderer is `astro`.
Keep the filename `jekyll.yml` because [the weekly refresh] dispatches it by name.
Both builds use the daily schedule, image optimization, and course fetcher.
Only the deploy job gets Pages write access.
A pull request builds without deploying.
A manual run from a branch other than `main` also stops before upload.

## Downstream readers

Keep the following files current while `intsystems-media` uses them.
Check these consumers when updating the corresponding records in `content/`.

| Consumer | Files to keep current until the reader migrates |
| --- | --- |
| `watch_conferences.py` | `_data/students.yml`, `_people/*.md` for OpenReview IDs, and `_data/conferences.yml` |
| `research_stats.py` | `_i18n/en/thesis.md` |
| `sync_site.py` | `_i18n/ru.yml`, `_people/`, `_course/`, `_i18n/en/thesis.md`, `_data/schedule.yml`, `_data/stats.yml`, and images |

All three readers live in [kisnikser/intsystems-media](https://github.com/kisnikser/intsystems-media/tree/main/scripts).
Run `node tools/review-data.mjs` to compare OpenReview IDs, Russian names, schedule entries, and thesis titles.
The preview job includes the report and runs `python scripts/build_research_map.py --check` to flag missing classifications without downloading PDFs or running the embedding model.

## Publishing source

Check the [Pages environment] against `git rev-parse origin/main` after `git fetch`.
The [Pages settings] API reported a legacy `gh-pages` source on December 28, 2026.
[The successful deployment] used the Actions artifact from `main` at `3f8371d`.
Check for competing publishers before changing the source or pushing to `gh-pages`.
Keep the site at the domain root.

## Rehearse locally

Follow [local setup] for Node, Ruby, course files, and Chromium.
Download the `github-pages` artifact from the successful run you verified.
Use a trusted run from this repository and an empty directory outside the checkout.
Set `RUN_ID` to the verified numeric run ID.
Keep this copy until the rollback window closes.

```sh
baseline=$(mktemp -d)
gh run download "$RUN_ID" --name github-pages --dir "$baseline"
mkdir "$baseline/site"
tar -xf "$baseline/artifact.tar" -C "$baseline/site"
```

If the artifact has expired, use the next successful deployment as the baseline.

From the candidate checkout, run the following in a subshell.

```sh
(
  set -e
  unset LOCAL_EDITOR
  export SITE_TARGET=production
  JEKYLL_ENV=production bundle exec jekyll build --baseurl ""
  npm run build
  npm test
  npm run test:flow
  npm run compare
  node tools/migration/check-release.mjs "$baseline/site"
)
```

The [release check] compares the published file inventory, canonical URLs, redirect targets, and Atom IDs with `dist/`.
It permits the omission of the three maintenance scripts Jekyll copied into each language tree.
It rejects preview edit links and local checkout paths.
A missing course file can mean the local cache predates the last deployment.
Refresh the files using [local setup] and repeat the check.

## Release

[The migration PR] deployed Jekyll at `de39408`.
It provides the rollback point for the Astro activation.
The deployment workflow selects `dist/` for Astro and `_site/` for Jekyll.
Review the `website-preview` artifact and both build results before merging a pull request.
Track unconfirmed dates in the [schedule questions].

## Verify the deployment

- Confirm the deployed SHA in the [Pages environment].
  Check both homepages, the schedule, admissions, a profile, a course download, a report, a thesis, and a blog article.
  Try an unknown URL and check the 404 page.
- Check that the pencil opens the displayed source on `main` and that **＋** opens the correct template.
  Close the editor without saving.
- Check both sitemaps and all four Atom endpoints.
  Verify that the two blog indexes lead to English originals and follow the [Search Console checklist].
- Hold new editorial changes until the smoke checks pass.
  Check the following scheduled rebuild as well.

## Roll back

If a build fails before deployment, check the last successful SHA before taking any action.
If the published Astro site is broken, revert the activation pull request on a new branch and merge the reviewed revert into `main`.
This restores the Jekyll selection and contributor instructions together.
Keep the migration files and history intact.

If content changed after activation, carry those edits into the Jekyll sources before the rollback where possible.
Record any pending changes for reconciliation.
Watch the new run until the deploy job succeeds, verify its SHA, and repeat the live checks against the Jekyll sources.
A rerun of an Astro revision still selects Astro.

[The Pages workflow]: ../.github/workflows/jekyll.yml
[The migration PR]: https://github.com/intsystems/intsystems.github.io/pull/40
[the weekly refresh]: ../.github/workflows/refresh-data.yml
[Pages environment]: https://github.com/intsystems/intsystems.github.io/deployments/github-pages
[Pages settings]: https://github.com/intsystems/intsystems.github.io/settings/pages
[the successful deployment]: https://github.com/intsystems/intsystems.github.io/actions/runs/52309973816
[schedule questions]: backlog.md#spring-2027
[local setup]: refactor.md#run-locally
[release check]: ../tools/migration/check-release.mjs
[Search Console checklist]: backlog.md#blog-discovery
