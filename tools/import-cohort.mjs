import {globSync,readFileSync} from "node:fs";
import {parse} from "yaml";
import {register,cohortPatch} from "../src/lib/registration.ts";

const [level,semester,file,...extra] = process.argv.slice(2);
if (!file || extra.length) throw Error("Usage: node tools/import-cohort.mjs LEVEL SEMESTER FILE");
const people = globSync("*.md",{cwd:"content/people"}).filter(path => !path.slice(0,-3).includes(".")).map(path => {
  const source = readFileSync("content/people/"+path,"utf8");
  const metadata = source.split(/^---\s*$/m)[1];
  if (!metadata) throw Error("Missing front matter in "+path);
  return {...parse(metadata),id:path.slice(0,-3)};
});
const result = register(readFileSync(file,"utf8"),people,level,semester);
if (result.errors.length) {
  console.error(result.errors.join("\n"));
  process.exitCode = 1;
} else {
  process.stdout.write(cohortPatch(result.drafts));
}
