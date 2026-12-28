import type { CollectionEntry } from "astro:content";
import { sourceError } from "./source-error";
import { termIndex, checkSubmission } from "./registry";

type Person = CollectionEntry<"people">["data"];
type Work = CollectionEntry<"reports"> | CollectionEntry<"theses">;

function heading(entry: Work) {
  const { level, year } = entry.data;
  const degree = { bachelor:"Bachelor’s", master:"Master’s", phd:"PhD" }[level];
  if (entry.collection === "theses") return degree + " Theses";
  if (level === "phd") return "PhD Students";
  if (level === "master" ? year !== 1 && year !== 2 : year !== 3 && year !== 4) {
    throw Error(entry.filePath + ": invalid year for " + level);
  }
  return degree + " Students (" + year + ["","st","nd","rd","th"][year!] + " year)";
}

export function archiveSections(entries: Work[], people: Map<string,Person>) {
  const periods = new Map<string, Work[]>();
  const authors = new Set<string>();
  for (let entry of entries) {
    const [period,slug] = entry.id.split("/");
    const {student,student_name,supervisors} = entry.data;
    if (entry.collection === "reports") termIndex(period);
    else if (!/^\d{4}$/.test(period)) throw Error(entry.filePath + ": invalid thesis year");
    const imported = entry.data.order !== undefined && student_name;
    if (student && ((!imported && student !== slug) || !people.has(student))) throw sourceError(entry,"student:", "Use the same ID for the filename, student field and profile in content/people/.");
    if (!student && !student_name) throw Error(entry.filePath + ": missing student");
    for (const advisor of supervisors) {
      if (typeof advisor === "string" && !people.has(advisor)) throw sourceError(entry,advisor,"Unknown supervisor "+advisor+". Use a profile ID from content/people/.");
    }
    if (entry.data.order === undefined) {
      if (!student || !supervisors.length || new Set(supervisors).size !== supervisors.length ||
          supervisors.some(id => typeof id !== "string")) {
        throw Error(entry.filePath + ": provide a student and distinct supervisor IDs");
      }
      if (entry.collection === "reports" && (!entry.data.links.length || entry.data.links.some(link => !link.url))) {
        throw Error(entry.filePath + ": provide research links");
      }
      try {
        const year = checkSubmission(people.get(student)!.education ?? [],period,entry.data.level,entry.data.year);
        if (entry.collection === "reports") entry = {...entry,data:{...entry.data,year}};
      } catch (error) {
        throw sourceError(entry,"level:",String(error)+" Check "+period+" against content/people/"+student+".md.");
      }
    }
    const key = period + "/" + (student ?? student_name);
    if (authors.has(key)) throw Error(entry.filePath + ": duplicate submission " + key);
    authors.add(key);
    if (!periods.has(period)) periods.set(period, []);
    periods.get(period)!.push(entry);
  }

  const counts = new Map<string,number>();
  const rank = (period: string) => period.includes("_") ? termIndex(period) : Number(period);
  return [...periods].sort(([a],[b]) => rank(b) - rank(a)).map(([period,works]) => {
    const title = period.replace("_"," ").replace(/^./, c => c.toUpperCase());
    const tables = new Map<string,Work[]>();
    works.sort((a,b) => (a.data.order ?? Infinity) - (b.data.order ?? Infinity) || a.id.localeCompare(b.id));
    for (const work of works) {
      const label = heading(work);
      if (!tables.has(label)) tables.set(label,[]);
      tables.get(label)!.push(work);
    }
    const groups = [...tables].map(([label,rows]) => {
      const base = label.toLowerCase().replace(/[’()]/g,"").replaceAll(" ","-");
      const n = counts.get(base) ?? 0;
      counts.set(base,n+1);
      const phd = label === "PhD Students";
      const columns = phd ? ["PhD Student","Year"] : ["Student"];
      columns.push("Title","Advisor");
      if (rows[0].collection === "reports") columns.push("Links");
      else columns.push("Link to Project","Link to Paper","Link to Slides");
      return {id: n ? base + "-" + n : base, label, rows, phd, columns};
    });
    return {title, id: period.replace("_","-"), groups};
  });
}
