import { config, languages, semesters } from "../../lib/site";

export function getStaticPaths() {
  const groups = ["all", "2", "3", "4", "5", "6", "phd"];
  return languages.flatMap(lang => groups.map(group => ({
    params:{feed:lang+"-"+group},props:{lang,group},
  })));
}

function escapeText(text: string) {
  return text.replace(/\\/g,"\\\\").replace(/\r\n?|\n/g,"\\n").replace(/[,;]/g,"\\$&");
}

function fold(line: string) {
  const parts = [""];
  for (const char of line) {
    if (Buffer.byteLength(parts.at(-1)!+char) > 75) parts.push(" ");
    parts[parts.length-1] += char;
  }
  return parts.join("\r\n");
}

export function GET({props:{lang,group}}) {
  const ru = lang === "ru";
  const calendar = ["BEGIN:VCALENDAR","VERSION:2.0","PRODID:-//Intsystems//Department dates//EN",
    "CALSCALE:GREGORIAN","X-WR-TIMEZONE:Europe/Moscow",
    "X-WR-CALNAME:"+(ru ? "Кафедра ИС" : "Intelligent Systems")+" · "+group];
  const stamp = new Date().toISOString().replace(/[-:]|\.\d+/g,"");
  for (const {id,data} of semesters) {
    const ids = new Set();
    for (const event of data.key_dates) {
      if (ids.has(event.id)) throw Error(id+": duplicate event "+event.id);
      ids.add(event.id);
      if (group !== "all" && event.groups && !event.groups.includes(group)) continue;
      const title = event[lang].replace(/\[([^\]]+)\]\([^)]+\)/g,"$1");
      const status = event.cancelled ? "CANCELLED" : data.draft ? "TENTATIVE" : "CONFIRMED";
      const label = event.cancelled ? (ru ? "Отменено" : "Cancelled") : data.draft ? (ru ? "Проект" : "Draft") : "";
      calendar.push("BEGIN:VEVENT","UID:"+id+"-"+event.id+"@intsystems.github.io",
        "DTSTAMP:"+stamp,"SEQUENCE:"+event.revision,"STATUS:"+status,
        "SUMMARY:"+escapeText((label ? label+" · " : "")+title),
        "URL:"+config.url+(ru ? "/ru" : "")+"/education/#"+id.replace("_","-"));
      if (event.time) {
        const start = new Date(event.date+"T"+event.time+":00+03:00");
        calendar.push("DTSTART:"+start.toISOString().replace(/[-:]|\.\d+/g,""));
      } else {
        const end = new Date(event.date_end ?? event.date);
        end.setUTCDate(end.getUTCDate()+1);
        calendar.push("DTSTART;VALUE=DATE:"+event.date.replaceAll("-",""),
          "DTEND;VALUE=DATE:"+end.toISOString().slice(0,10).replaceAll("-",""));
      }
      calendar.push("END:VEVENT");
    }
  }
  calendar.push("END:VCALENDAR","");
  return new Response(calendar.map(fold).join("\r\n"),{headers:{"Content-Type":"text/calendar; charset=utf-8"}});
}
