import type { CollectionEntry } from "astro:content";

type Person = CollectionEntry<"people">["data"];
type Education = NonNullable<Person["education"]>[number];
type Team = CollectionEntry<"offerings">["data"];

export function termIndex(id: string) {
  const match = /^(spring|fall)_(\d{4})$/.exec(id);
  if (!match) throw Error("Invalid semester " + id);
  return Number(match[2]) * 2 + Number(match[1] === "fall");
}

export function enrollment(track: Education, now: number) {
  const start = track.start ? termIndex(track.start) : undefined;
  const end = track.end ? termIndex(track.end) : undefined;
  if (start !== undefined && end !== undefined && start > end) throw Error("Enrollment ends before admission");
  if (track.outcome && end === undefined) throw Error("An outcome needs an end semester");
  const firstYear = { bachelor: 3, master: 5, phd: 1 }[track.level];
  const first = track.start_course ?? firstYear;
  if (track.level !== "phd" && (first < firstYear || first > firstYear + 1)) {
    throw Error("Invalid start_course for " + track.level + ". Use " + firstYear + " or " + (firstYear + 1) + ".");
  }
  if (start !== undefined && start > now) return;
  if (end !== undefined && end < now) return track.outcome === "graduated" ? { group: "alumni", year: undefined } : undefined;
  const year = start === undefined ? undefined : first + Math.ceil(now / 2) - Math.ceil(start / 2);
  if (track.level === "phd") return { group: "phd", year };
  if (!year || year > (track.level === "bachelor" ? 4 : 6)) return;
  return { group: "c" + year, year };
}

export function checkEducation(tracks: Education[], now: number) {
  for (const [i,track] of tracks.entries()) {
    const start = track.start ? termIndex(track.start) : undefined;
    if (!track.start && track.level !== "phd" && (!track.end || termIndex(track.end) >= now)) {
      throw Error("Add the start semester for the "+track.level+" program.");
    }
    enrollment(track,start ?? 0);
    const advisors = track.supervisors ?? [];
    if (new Set(advisors).size !== advisors.length) throw Error("Duplicate supervisor for " + track.level);
    for (const other of tracks.slice(0,i)) {
      if (other.level !== track.level) continue;
      const term = Math.max(start ?? 0,other.start ? termIndex(other.start) : 0);
      const active = (item: Education) => {
        const state = enrollment(item,term);
        return state && state.group !== "alumni";
      };
      if (active(track) && active(other)) throw Error("Overlapping " + track.level + " enrollments");
    }
  }
}

export function submissionPrograms(education: Education[], period: string) {
  const thesis = /^\d{4}$/.test(period);
  const terms = thesis ? ["spring_" + period, "fall_" + period] : [period];
  const programs: Partial<Record<Education["level"], { year?: number }>> = {};
  for (const track of education) {
    for (const term of terms) {
      const state = enrollment(track, termIndex(term));
      if (!state || state.group === "alumni") continue;
      const year = track.level === "master" && state.year ? state.year - 4 : state.year;
      programs[track.level] = { year: thesis ? undefined : year };
      break;
    }
  }
  return programs;
}

export function checkSubmission(education: Education[], period: string, level: string, year?: number) {
  const programs = submissionPrograms(education,period);
  if (!Object.hasOwn(programs,level)) throw Error("No matching enrollment.");
  if (!period.includes("_")) return;
  const expected = programs[level as Education["level"]]!.year;
  if (level === "phd") {
    if (!Number.isSafeInteger(year) || year! < 1) throw Error("Add the PhD year of study.");
    return year;
  }
  if (year !== undefined && expected !== year) throw Error("Incorrect year of study. Remove year to calculate it from the profile.");
  return expected;
}

type Career = Pick<Person,"degrees" | "affiliations">;

export function checkCareer({degrees = [],affiliations = []}: Career) {
  if (new Set(degrees.map(d => d.degree)).size !== degrees.length) {
    throw Error("This degree is already recorded.");
  }
  const phd = degrees.find(d => d.degree === "phd")?.year;
  const dsc = degrees.find(d => d.degree === "dsc")?.year;
  if (phd && dsc && dsc < phd) {
    throw Error("Check the order of the degree dates.");
  }
  const faculty = affiliations.filter(a => a.role === "faculty").sort((a,b) => (a.start ?? 0) - (b.start ?? 0));
  for (const [i,role] of faculty.entries()) {
    if (i && (faculty[i-1].end ?? Infinity) >= (role.start ?? 0)) {
      throw Error("Teaching is already recorded for these years.");
    }
  }
}

export function directoryGroup(person: Person, now: number, teaching: boolean) {
  const year = Math.floor(now / 2);
  const roles = person.affiliations?.filter(a => (a.start ?? 0) <= year && (a.end ?? Infinity) >= year) ?? [];
  if (roles.some(a => a.role === "founder")) return "hotd";
  if (!person.directory && !roles.length && !teaching) return;
  const degrees = person.degrees?.filter(d => !d.year || d.year <= year);
  if (degrees?.some(d => d.degree === "dsc")) return "dos";
  if (degrees?.some(d => d.degree === "phd")) return "phd";
  const active = person.education?.map(t => enrollment(t, now)?.group).filter(g => g && g !== "alumni");
  if (active?.includes("phd")) return "pgs";
  return active?.length ? "gs" : person.legacy_group ?? "other";
}

export function teachers(team: Team) {
  return [...new Set([team.organizers, team.lecturers, team.instructors, team.assistants].flatMap(ids => ids ?? []))];
}

export function localized(text: { en?: string; ru?: string }, lang: "en" | "ru") {
  return text[lang] ?? text.en ?? text.ru;
}
