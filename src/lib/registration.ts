export const columns = ["name_ru","name_en","supervisor","topic","github","openreview"];
export type Identity = {
  id: string;
  name: {ru?: string; en?: string};
  github?: string;
  openreview?: string[];
};

export type Draft = {id: string; path: string; yaml: string};

function cells(line: string, separator: string) {
  const values: string[] = [];
  let value = "";
  let quoted = false;
  let closed = false;
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (quoted) {
      if (char !== '"') value += char;
      else if (line[i+1] === '"') { value += char; i++; }
      else { quoted = false; closed = true; }
    } else if (char === separator) {
      values.push(value);
      value = "";
      closed = false;
    } else if (char === '"' && !value && !closed) quoted = true;
    else if (closed || (char === '"' && separator !== "\t")) return;
    else value += char;
  }
  if (!quoted) return [...values, value];
}

const normalize = (s: string) => s.trim().replace(/\s+/g," ").toLowerCase().replaceAll("ё","е");
function personId(ru: string, en: string) {
  const initials: Record<string,string> = {
    а:"a", б:"b", в:"v", г:"g", д:"d", е:"e", ё:"e", ж:"z", з:"z", и:"i", й:"y",
    к:"k", л:"l", м:"m", н:"n", о:"o", п:"p", р:"r", с:"s", т:"t", у:"u", ф:"f",
    х:"k", ц:"t", ч:"c", ш:"s", щ:"s", ы:"y", э:"e", ю:"y", я:"y",
  };
  const parts = ru.toLowerCase().split(" ");
  const middle = parts.length === 3 ? initials[parts[2][0]] : "";
  const english = en.toLowerCase().normalize("NFD").replace(/\p{M}/gu,"").split(" ");
  const surname = english.at(-1)!.replace(/['’]/g,"");
  return surname + "_" + english[0][0] + (middle ?? "");
}

const keys = (p: Identity) => [
  "id:" + p.id, ...Object.values(p.name).filter(Boolean).map(n => "name:" + normalize(n!)),
  ...(p.github ? ["github:" + p.github.toLowerCase()] : []), ...(p.openreview ?? []),
];

function newIdentity(ru: string, en: string): Identity | {error:string} {
  if (!/^\p{Script=Cyrillic}[\p{Script=Cyrillic}’'-]*(?: \p{Script=Cyrillic}[\p{Script=Cyrillic}’'-]*)+$/u.test(ru) ||
      !/^[A-Za-z][\p{Script=Latin}'’-]*(?: [\p{Script=Latin}'’-]+)+$/u.test(en)) {
    return {error:"Enter both names in the order shown."};
  }
  const id = personId(ru,en);
  if (!/^[a-z][a-z-]*_[a-z]{1,2}$/.test(id)) return {error:"Check the English surname."};
  return {id,name:{en,ru}};
}

export function register(
  input: string, people: Identity[], level: string, start: string,
) {
  const errors: string[] = [];
  const drafts: Draft[] = [];
  const seen = new Map<string,string>();
  const known = new Set(people.map(p => p.id));
  for (const p of people) for (const key of keys(p)) seen.set(key, p.id);

  if (!["bachelor","master","phd"].includes(level) || !/^(spring|fall)_\d{4}$/.test(start)) {
    return {drafts, errors:["Check the program and semester."]};
  }
  const lines = input.replace(/^\uFEFF/,"").split(/\r\n?|\n/);
  const first = lines.find(line => line.trim()) ?? "";
  const separator = first.match(/[\t;,]/)?.[0] ?? ",";
  const rows = lines.map(line => cells(line,separator));
  let headerSize = 0;
  let started = false;
  rows.forEach((row, i) => {
    const rowLabel = "Row " + (i+1);
    const error = (msg: string) => { errors.push(rowLabel + " — " + msg); };
    if (row?.every(s => !s.trim())) return;
    if (!row || row.length < 2 || row.length > columns.length || (headerSize && row.length !== headerSize)) {
      return error("Check the columns and quotes. Use one line per student.");
    }
    if (row.some(v => /[\p{Cc}\uFFFD]/u.test(v))) return error("Check the text encoding.");
    const fields = row.map(v => v.trim().replace(/\s+/g," "));
    if (!started && fields[0] === columns[0]) {
      started = true;
      if (fields.some((v,j) => v !== columns[j])) return error("Use the template column order.");
      headerSize = fields.length;
      return;
    }
    started = true;
    const [ru,en,supervisor,topic,handle,review] = fields;
    const github = handle?.replace(/^@/,"");
    const candidate = newIdentity(ru,en);
    if ("error" in candidate) return error(candidate.error);
    const {id} = candidate;
    if (supervisor && !known.has(supervisor)) return error("Unknown supervisor ID.");
    if (handle && (!/^[a-z0-9]+(-[a-z0-9]+)*$/i.test(github) || github.length > 39)) {
      return error("Check the GitHub username.");
    }
    if (review && !/^~[\p{L}\d_.-]+\d+$/u.test(review)) return error("Check the OpenReview ID.");
    const identity = keys({id,name:{en,ru},github,openreview:review ? [review] : []});
    const match = identity.find(k => seen.has(k));
    if (match) {
      const existing = seen.get(match)!;
      return error("Possible duplicate" + " — " + existing);
    }
    for (const key of identity) seen.set(key, rowLabel + " (" + id + ")");
    const quote = (value: string | string[]) => JSON.stringify(value);
    const yaml = [
      "name:", "  ru: " + quote(ru), "  en: " + quote(en),
      ...(github ? ["github: " + quote(github)] : []),
      ...(review ? ["openreview: " + quote([review])] : []),
      "education:", "  - level: " + level, "    start: " + start,
      ...(supervisor ? ["    supervisors: " + quote([supervisor])] : []),
      ...(topic ? ["    topic: " + quote(topic)] : []),
    ].join("\n") + "\n";
    drafts.push({id,path:"content/people/" + id + ".md",yaml});
  });
  if (!drafts.length && !errors.length) errors.push("Add at least one student.");
  return {drafts: errors.length ? [] : drafts, errors};
}

export function cohortPatch(drafts: Draft[]) {
  return drafts.map(({path,yaml}) => {
    const lines = ["---",...yaml.trimEnd().split("\n"),"---"];
    return [
      "diff --git a/" + path + " b/" + path, "new file mode 100644",
      "--- /dev/null", "+++ b/" + path, "@@ -0,0 +1," + lines.length + " @@",
      ...lines.map(line => "+" + line),
    ].join("\n") + "\n";
  }).join("");
}
