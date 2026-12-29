import {globSync,readFileSync} from "node:fs";
import {basename} from "node:path";
import {isDeepStrictEqual} from "node:util";
import {parse} from "yaml";

const read = file => readFileSync(file,"utf8");
const data = file => parse(read(file));
const front = file => parse(read(file).split("\n---",1)[0]);
const profiles = pattern => new Map(globSync(pattern).filter(file => !basename(file,".md").includes("."))
  .map(file => [basename(file,".md"),front(file)]));
const people = profiles("content/people/*.md");
const legacy = profiles("_people/*.md");
const legacyCourses = profiles("_course/*.md");
const roster = data("_data/students.yml");
const translations = data("_i18n/ru.yml");
const theses = read("_i18n/en/thesis.md");
const schedule = data("_data/schedule.yml").semesters;
const discrepancies = [];
const oldIds = new Map([...roster.students,...roster.external].map(p => [p.id,p]));
const identifiers = (id,profiles,students) => [...new Set([...(profiles.get(id)?.openreview ?? []),
  ...(students?.get(id)?.openreview ?? [])])].sort();
for (const id of new Set([...oldIds.keys(),...legacy.keys(),...Object.keys(translations.people),...people.keys()])) {
  if (!isDeepStrictEqual(identifiers(id,legacy,oldIds),identifiers(id,people)))
    discrepancies.push("watch_conferences.py · OpenReview · "+id);
  if ((legacy.has(id) || translations.people[id] || people.get(id)?.directory) &&
      (!legacy.has(id) || !people.has(id) || translations.people[id] !== people.get(id).name.ru))
    discrepancies.push("sync_site.py · profile · "+id);
}
const courses = new Map(globSync("content/courses/*/index.md").map(file => [file.split("/")[2],front(file)]));
for (const id of new Set([...Object.keys(translations.courses),...legacyCourses.keys(),...courses.keys()])) {
  if (!legacyCourses.has(id) || !courses.has(id) || translations.courses[id] !== courses.get(id).title.ru)
    discrepancies.push("sync_site.py · course · "+id);
}
const terms = new Map(globSync("content/schedule/*.yml").map(file => [basename(file,".yml"),data(file)]));
for (const id of new Set([...schedule.map(term => term.id),...terms.keys()])) {
  const old = schedule.find(term => term.id === id);
  const term = terms.get(id);
  const dates = (term?.key_dates ?? []).filter(event => !event.cancelled).map(event => {
    const {id,groups,time,revision,cancelled,...item} = event;
    const prefix = time ? time+" " : "";
    return {...item,en:prefix+item.en,ru:prefix+item.ru};
  });
  if (!old || !term || !isDeepStrictEqual(old.key_dates ?? [],dates) ||
      !isDeepStrictEqual(old.groups,term.groups) ||
      ["start","end","draft","featured"].some(key => old[key] !== term[key]))
    discrepancies.push("sync_site.py · semester · "+id);
}
const titles = new Map();
let year;
for (const line of theses.split("\n")) {
  if (/^### \d{4}$/.test(line)) year = line.slice(4);
  if (!line.startsWith("|") || /^\|\s*(:?-|Student\s*\|)/.test(line)) continue;
  const key = year+" "+line.split("|")[2].trim();
  titles.set(key,(titles.get(key) ?? 0)+1);
}
const pending = [];
for (const file of globSync("content/research/*/*/*.yml").sort()) {
  const entry = data(file);
  if (file.includes("/theses/")) {
    const key = file.split("/")[3]+" "+entry.title;
    if (titles.get(key)) titles.set(key,titles.get(key)-1);
    else discrepancies.push("research_stats.py and sync_site.py · "+file);
  }
  if (entry.student) continue;
  const candidates = [...people].filter(([,p]) => Object.values(p.name).includes(entry.student_name)).map(([id]) => id);
  pending.push({file,name:entry.student_name,period:file.split("/")[3],source:entry.student_url,
    supervisors:entry.supervisors,links:entry.links ?? [entry.paper,entry.project,entry.slides],candidates});
}
for (const [title,n] of titles) {
  if (n) discrepancies.push("research_stats.py and sync_site.py · legacy only · "+title);
}
if (process.argv.includes("--queue")) {
  console.log(JSON.stringify(pending,null,2));
} else {
  console.log("## intsystems-media compatibility");
  console.log(discrepancies.length+" differences in OpenReview IDs, Russian names, schedule data and thesis titles.");
  for (const message of discrepancies) console.log("- "+message);
  console.log("\n"+pending.length+" archive records need identity review. Run node tools/review-data.mjs --queue locally.");
}
