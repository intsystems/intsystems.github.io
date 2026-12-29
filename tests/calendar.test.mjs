import {globSync,readFileSync} from "node:fs";
import test from "node:test";
import {parse} from "yaml";
import {basename} from "node:path";
import assert from "node:assert/strict";

const read = file => readFileSync("dist/"+file,"utf8");
test("Subscriptions preserve event identity, Moscow times and cohort boundaries", () => {
  const terms = globSync("content/schedule/*.yml").map(file => ({
    id:basename(file,".yml"), ...parse(readFileSync(file,"utf8")),
  }));
  for (const lang of ["en","ru"]) {
    const page = read((lang === "ru" ? "ru/" : "")+"education/index.html");
    for (const group of ["all","2","3","4","5","6","phd"]) {
      const file = "calendar/"+lang+"-"+group+".ics";
      assert(page.includes('href="/'+file+'"'));
      const calendar = read(file);
      assert(calendar.split("\r\n").every(line => Buffer.byteLength(line) <= 75));
      const events = calendar.replaceAll("\r\n ","").split("BEGIN:VEVENT\r\n").slice(1);
      const ids = events.map(event => event.match(/^UID:([^@]+)@/m)[1]);
      assert.equal(new Set(ids).size,events.length);
      const expected = [];
      for (const term of terms) for (const date of term.key_dates ?? []) {
        if (group !== "all" && date.groups && !date.groups.includes(group)) continue;
        const id = term.id+"-"+date.id;
        expected.push(id);
        const event = events[ids.indexOf(id)];
        assert(event,id);
        assert(event.includes("SEQUENCE:"+(date.revision ?? 0)));
        assert(event.includes("STATUS:"+(date.cancelled ? "CANCELLED" : term.draft ? "TENTATIVE" : "CONFIRMED")));
        if (date.time) {
          const utc = event.match(/DTSTART:(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)00Z/);
          const time = new Date(Date.UTC(+utc[1],+utc[2]-1,+utc[3],+utc[4],+utc[5]));
          assert.equal(time.toLocaleString("sv-SE",{timeZone:"Europe/Moscow"}),date.date+" "+date.time+":00");
        } else {
          assert(event.includes("DTSTART;VALUE=DATE:"+date.date.replaceAll("-","")));
          const end = new Date(Date.parse(date.date_end ?? date.date)+86400000);
          assert(event.includes("DTEND;VALUE=DATE:"+end.toISOString().slice(0,10).replaceAll("-","")));
        }
      }
      assert.deepEqual(ids.sort(),expected.sort());
      assert(!calendar.includes("{baseurl}"));
    }
  }
});
