import { getCollection } from "astro:content";
import { winterTheme } from "./winter";
import { sourceError } from "./source-error";
import { checkCareer, checkEducation, teachers, termIndex } from "./registry";

export type Language = "en" | "ru";
export const languages = ["en", "ru"] as const;
export const config = (await getCollection("config"))[0].data;
export const translations = Object.fromEntries((await getCollection("translations")).map(e => [e.id, e.data]));
export const people = (await getCollection("people")).sort((a,b) => a.id.localeCompare(b.id));
export const courses = (await getCollection("courses")).sort((a,b) => a.id.localeCompare(b.id));
export const semesters = (await getCollection("schedule")).sort((a,b) => termIndex(a.id) - termIndex(b.id));
const offerings = await getCollection("offerings");
const prose = new Map((await getCollection("prose")).filter(e => e.body?.trim()).map(e => [e.id, e]));
export const materials = new Map((await getCollection("materials")).map(e => [e.id, e]));
export const byPerson = new Map(people.map(e => [e.id, e.data]));
export const byCourse = new Map(courses.map(e => [e.id, e.data]));
export const today = new Date().toLocaleDateString("sv-SE", { timeZone: "Europe/Moscow" });
export const winter = winterTheme(config.winter_theme, today);
const current = semesters.find(s => s.data.start <= today && today <= s.data.end);
const [year, month] = today.split("-").map(Number);
export const now = current ? termIndex(current.id) : year * 2 + (month >= 9 ? 1 : month === 1 ? -1 : 0);

export function text(folder: string, lang: Language, suffix = "") {
  return prose.get(folder + "/" + lang + suffix) ?? prose.get(folder + "/" + (lang === "ru" ? "en" : "ru") + suffix);
}

export function description(entry: (typeof people)[number] | (typeof courses)[number], lang: Language) {
  const key = entry.collection === "people" ? "people/"+entry.id+"." : "courses/"+entry.id+"/";
  return prose.get(key+lang) ?? (entry.body?.trim() ? entry : prose.get(key+(lang === "ru" ? "en" : "ru")));
}

export function teams(id: string) {
  return offerings.filter(e => e.id.startsWith(id + "/offerings/"))
    .sort((a,b) => termIndex(b.id.split("/")[2]) - termIndex(a.id.split("/")[2]));
}

export function team(id: string, semester?: string) {
  const options = teams(id);
  const selected = semester ? options.find(o => o.id.endsWith("/" + semester)) :
    options.find(o => termIndex(o.id.split("/")[2]) <= now) ?? options.at(-1);
  return teachers(selected?.data ?? byCourse.get(id)!);
}

export const instructors = new Set(courses
  .filter(c => ["master","bachelor"].includes(c.data.type))
  .flatMap(c => current ? team(c.id,current.id) : team(c.id)));

const allTeachers = new Set([...courses,...offerings].flatMap(c => teachers(c.data)));

export function hasProfile(id: string) {
  const p = byPerson.get(id)!;
  return Boolean(p.directory || p.degrees?.length || p.education?.length || p.affiliations?.length || allTeachers.has(id));
}

function checkPeople(entry: {filePath?: string}, ids: string[]) {
  for (const id of ids) {
    if (!byPerson.has(id)) throw sourceError(entry,id,"Unknown person "+id+". Check the filename in content/people/.");
  }
}

const featured = (await getCollection("featured"))[0];
checkPeople(featured,featured.data.people);
for (const id of featured.data.people) {
  if (!hasProfile(id)) throw Error(featured.filePath+": featured person "+id+" needs a public profile.");
}

const identities = new Map<string,string>();
for (const p of people) {
  if (!/^[a-z0-9_-]+$/.test(p.id) || p.id === "lastname_ii") throw Error(p.filePath + ": choose a unique lowercase person ID.");
  for (const t of p.data.education ?? []) {
    checkPeople(p, t.supervisors ?? []);
  }
  try {
    checkEducation(p.data.education ?? [],now);
    checkCareer(p.data);
  } catch (error) { throw Error(p.filePath + ": " + error); }
  for (const key of [p.data.github?.toLowerCase(), p.data.orcid, ...p.data.openreview ?? []]) {
    if (!key) continue;
    if (identities.has(key)) throw sourceError(p,key,"Identity already listed in content/people/" + identities.get(key) + ".md. Update the existing record.");
    identities.set(key, p.id);
  }
}
for (const c of courses) {
  if (c.id === "course_id") throw Error(c.filePath + ": replace course_id with the course name.");
  checkPeople(c,teachers(c.data));
}
for (const entry of prose.values()) {
  if (entry.id.startsWith("people/")) {
    const [id,lang] = entry.id.slice(7).split(".");
    if (!byPerson.has(id) || !languages.includes(lang as Language)) {
      throw Error(entry.filePath + ": expected an existing profile ID followed by .ru.md or .en.md.");
    }
  }
}
for (const o of offerings) {
  checkPeople(o,teachers(o.data));
  const [id,,term] = o.id.split("/");
  termIndex(term);
  if (!byCourse.has(id)) throw Error(o.filePath + ": unknown course " + id);
}
for (const m of materials.values()) {
  checkPeople(m, m.data.weeks.flatMap(w => w.teacher ? [w.teacher] : []));
}
for (const [i,s] of semesters.entries()) {
  termIndex(s.id);
  if (s.data.end < s.data.start || (i && semesters[i-1].data.end >= s.data.start)) {
    throw Error(s.filePath + ": inverted or overlapping semester");
  }
  for (const g of s.data.groups) for (const item of g.courses) {
    if (item.course_id === "research_work") continue;
    if (!byCourse.has(item.course_id)) throw sourceError(s,item.course_id,"Unknown course "+item.course_id+". Check the directory name in content/courses/.");
    if (teams(item.course_id).length && !teams(item.course_id).some(o => o.id.endsWith("/" + s.id))) {
      throw Error(s.filePath + ": missing offering for " + item.course_id);
    }
  }
}

export function fullDate(lang: Language, date: string) {
  return new Date(date).toLocaleDateString(lang === "ru" ? "ru-RU" : "en-US",
    {timeZone:"UTC",month:"long",day:"numeric",year:"numeric"});
}

export function dateLabel(t: Record<string,any>, lang: Language, date: Date | string, end?: string) {
  const d = new Date(date);
  const month = t.months["m" + (d.getUTCMonth() + 1)];
  const day = String(d.getUTCDate()) + (end ? "-" + new Date(end).getUTCDate() : "");
  return lang === "en" ? month + " " + day : day + " " + month;
}
