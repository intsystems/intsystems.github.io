import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

const name = z.strictObject({ en: z.string().min(1).optional(), ru: z.string().min(1).optional() })
  .refine(n => n.en || n.ru, "Provide at least one name");
const term = z.string().regex(/^(spring|fall)_\d{4}$/);
const ids = z.array(z.string().regex(/^[a-z0-9_-]+$/));
const url = z.url({ protocol: /^https?$/ }).optional();
const year = z.int().min(1900);
const team = {
  organizers: ids.optional(), lecturers: ids.optional(),
  instructors: ids.optional(), assistants: ids.optional(),
};
const person = z.strictObject({
  name, directory: z.boolean().optional(), legacy_group: z.enum(["gs", "pgs"]).optional(),
  avatar: z.string().optional(), mail: z.email().optional(), telegram: z.string().optional(),
  site: url, scholar: url, mathnet: url, scopus: url, orcid: url, elib: url,
  github: z.string().optional(), openreview: z.array(z.string()).optional(),
  education: z.array(z.strictObject({
    level: z.enum(["bachelor", "master", "phd"]),
    start: term.optional(), end: term.optional(), start_course: z.int().positive().optional(),
    outcome: z.enum(["graduated", "left", "transferred"]).optional(),
    supervisors: ids.optional(), topic: z.string().optional(),
  })).optional(),
  degrees: z.array(z.strictObject({
    degree: z.enum(["phd", "dsc"]), year: year.optional(),
  })).optional(),
  affiliations: z.array(z.strictObject({
    role: z.enum(["founder", "head", "faculty"]), start: year.optional(), end: year.optional(),
  }).refine(a => !a.start || !a.end || a.start <= a.end, "Affiliation ends before it starts")).optional(),
});

const date = z.union([z.iso.date(), z.date().transform(value => value.toISOString().slice(0, 10))]);
const semester = z.strictObject({
  start: date, end: date, draft: z.boolean().default(false), featured: z.boolean().default(false),
  key_dates: z.array(z.strictObject({
    id: z.string().regex(/^[a-z0-9-]+$/),
    groups: z.array(z.enum(["2","3","4","5","6","phd"])).nonempty().optional(),
    time: z.string().regex(/^([01]\d|2[0-3]):[0-5]\d$/).optional(),
    revision: z.int().nonnegative().default(0), cancelled: z.boolean().default(false),
    date: date, date_end: date.optional(),
    en: z.string(), ru: z.string(), tag: z.literal("admission").optional(),
  }).refine(d => !d.date_end || (!d.time && d.date_end >= d.date), "Check the date range")).default([]),
  groups: z.array(z.strictObject({
    year_of_study: z.int().positive(), semester: z.int().positive(), day: z.enum(["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]),
    courses: z.array(z.strictObject({
      time: z.string(), course_id: z.string(), type: z.enum(["lecture", "seminar"]).optional(),
    })),
  })),
});

function source(base: string, pattern: string | string[]) {
  return glob({ base, pattern, generateId: ({ entry }) =>
    entry.replace(/\/index\.md$/, "").replace(/\.(md|yml)$/, "") });
}

const citation = z.strictObject({
  label: z.string().min(1), url, before: z.string().optional(),
});
const work = z.strictObject({
  student: z.string().optional(), student_name: z.string().min(1).optional(), student_url: url,
  level: z.enum(["bachelor","master","phd"]), year: z.int().positive().optional(),
  title: z.string().min(1), supervisors: z.array(z.union([z.string().min(1),citation])),
  order: z.int().positive().optional(),
});
const thesisLink = citation.extend({ url: z.url({ protocol: /^https?$/ }) });

export const collections = {
  redirects: defineCollection({loader:source("redirects","*.md")}),
  blog: defineCollection({
    loader:source("content/blog","*.md"),
    schema:z.strictObject({
      title:z.string().min(1),date,updated:date.optional(),lang:z.literal("en").default("en"),
      authors:z.array(z.string().min(1)).min(1),summary:z.string().min(1),
      tags:z.array(z.string()).default([]),cover:z.string().optional(),
      read_time:z.int().positive().optional(),order:z.int().positive().optional(),
    }),
  }),
  map: defineCollection({loader:source("_data","research_map.yml")}),
  deadlines: defineCollection({loader:source("_data","conferences.yml")}),
  stats: defineCollection({loader:source("_data","stats.yml")}),
  featured: defineCollection({loader:source("content/pages/home","featured.yml"),schema:z.strictObject({people:ids})}),
  reports: defineCollection({
    loader: source("content/research/reports", "*/*.yml"),
    schema: work.extend({ year: z.int().positive().optional(), links: z.array(citation) }),
  }),
  theses: defineCollection({
    loader: source("content/research/theses", "*/*.yml"),
    schema: work.extend({ project: thesisLink, paper: thesisLink, slides: thesisLink }),
  }),
  people: defineCollection({ loader: source("content/people", "!(*.*).md"), schema: person }),
  courses: defineCollection({
    loader: source("content/courses", "*/index.md"),
    schema: z.strictObject({ title: name, type: z.enum(["bachelor", "master", "deprecated", "draft"]), site: url, ...team }),
  }),
  offerings: defineCollection({ loader: source("content/courses", "*/offerings/*.yml"), schema: z.strictObject(team) }),
  schedule: defineCollection({ loader: source("content/schedule", "*.yml"), schema: semester }),
  prose: defineCollection({ loader: source("content", ["people/*.*.md","courses/*/{en,ru}*.md","pages/**/*.md","research/*/*.md"]) }),
  translations: defineCollection({ loader: source("_i18n", "*.yml") }),
  materials: defineCollection({ loader: source("_data/courses", "*.yml") }),
  config: defineCollection({ loader: source(".", "_config.yml") }),
};
