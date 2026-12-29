import {enrollment} from "./registry";
import type {CollectionEntry} from "astro:content";
import {now, translations, type Language} from "./site";

function plainText(value?:string) {
  return value && !/TODO|https?:|@|[`<>{}\[\]*|$]/i.test(value) ? value.trim() : undefined;
}

export function pageSummary(lang:Language, slug:string, title:string,
  entry?:CollectionEntry<"people"> | CollectionEntry<"courses">, body?:string) {
  const t = translations[lang];
  const ru = lang === "ru";
  const brand = t.site.seo.brand;
  const types = t.site.global.course.types;
  if (entry?.collection === "people") {
    const p = entry.data;
    const interests = ru ? body?.match(/^\*\*Професси?ональные интересы:\*\*\s*(.+)$/im)
      : body?.match(/^\*\*Professional interests:\*\*\s*(.+)$/im);
    const track = p.education?.findLast(e => e.outcome !== "left" && enrollment(e,now));
    const degree = p.degrees?.findLast(d => !d.year || d.year <= Math.floor(now/2))?.degree;
    const level = track && t.students.levels[track.level];
    const program = level && (ru ? level : level+" program");
    const qualification = degree === "dsc" ? (ru ? "Доктор наук" : "Doctor of Science") :
      degree === "phd" ? "PhD" : program;
    const topic = track?.topic && /[а-яё]/i.test(track.topic) === ru ? plainText(track.topic) : undefined;
    const detail = plainText(interests?.[1])?.split(/, (?![^()]*\))/).slice(0,3).join(", ") ?? topic;
    return [title,qualification,detail ?? brand].filter(Boolean).join(" · ");
  }
  if (entry?.collection === "courses") {
    const intro = body?.split(/\n\s*\n/).find(part => part.trim() && !part.trim().startsWith("#"));
    const sentence = plainText(intro?.trim().match(/^.+?[.!?](?=\s|$)/)?.[0]);
    const status = entry.data.type;
    const program = ru && status === "deprecated" ? "Архивный курс" :
      !ru && status === "bachelor" ? "Bachelor’s course" :
      !ru && status === "master" ? "Master’s course" : types[status];
    return title+" · "+program+". "+(sentence && /[а-яё]/i.test(sentence) === ru ? sentence : brand);
  }
  const lists:Record<string,string> = {
    course:ru ? "Курсы кафедры интеллектуальных систем МФТИ для бакалавров и магистрантов, архивные курсы и курсы в разработке." :
      "Browse MIPT Intelligent Systems courses for bachelor’s and master’s students, archived courses, and courses in development.",
    instructors:ru ? "Основатели, преподаватели и аспиранты кафедры интеллектуальных систем МФТИ, их научные интересы и курсы." :
      "Meet the founders, instructors, and PhD students of the Intelligent Systems Department at MIPT.",
    students:ru ? "Студенты и выпускники кафедры интеллектуальных систем МФТИ по годам обучения, их научные руководители и годы выпуска." :
      "Browse MIPT Intelligent Systems students by year of study and find supervisors and alumni graduation dates.",
    education:ru ? "Расписание занятий кафедры интеллектуальных систем МФТИ, преподаватели, важные даты, подписка на календарь и архив семестров." :
      "Find class times, instructors, key dates, calendar subscriptions, and past schedules for the Intelligent Systems Department at MIPT.",
  };
  return lists[slug];
}
