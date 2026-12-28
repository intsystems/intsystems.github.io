import test from "node:test";
import assert from "node:assert/strict";
import {register,cohortPatch,columns} from "../src/lib/registration.ts";

const people = [{id:"advisor",name:{en:"Existing Name",ru:"Фёдоров Пётр"},github:"holder",openreview:["~Existing_Name1"]}];
const create = input => register(Array.isArray(input) ? input.join("\t") : input,people,"master","spring_2027");
const row = ["Иванов Иван Иванович","Ivan Ivanov","advisor",'Learning: "A" #1',"@ivan","~Ivan_Ivanov1"];

test("TSV and CSV imports agree on IDs, paths and quoted YAML", () => {
  const csv = "\uFEFF" + columns.join(",") + '\r\nИванов Иван Иванович,Ivan Ivanov,advisor,"Learning: ""A"" #1",@ivan,~Ivan_Ivanov1\r\n';
  const single = create(row);
  assert.deepEqual(single.errors,[]);
  assert.deepEqual(create(csv),single);
  assert.deepEqual(create(csv.replaceAll(",",";")),single);
  const draft = single.drafts[0];
  assert.equal(draft.path,"content/people/ivanov_ii.md");
  assert(draft.yaml.includes('topic: "Learning: \\"A\\" #1"'));
  assert(draft.yaml.includes('github: "ivan"'));
  assert(!draft.yaml.includes("year:"));
});

test("Cohort patches only create files and omit missing optional data", () => {
  const result = create("Иванов Иван\tIvan Ivanov\n\nСемёнова Анна Юрьевна\tAnna Semenova\tadvisor\tOne, two");
  assert.deepEqual(result.errors,[]);
  assert.deepEqual(result.drafts.map(d => d.id),["ivanov_i","semenova_ay"]);
  assert(!result.drafts[0].yaml.includes("supervisors"));
  assert(result.drafts[1].yaml.includes('topic: "One, two"'));
  assert.equal(cohortPatch(result.drafts).split("new file mode").length,3);
});

test("Block possible matches in the full registry or earlier in a batch", () => {
  for (const [i,value] of [[0,"Федоров   Петр"],[1,"existing NAME"],[4,"@Holder"],[5,"~Existing_Name1"]]) {
    const result = create(row.with(i,value));
    assert.match(result.errors[0],/advisor/);
    assert.deepEqual(result.drafts,[]);
  }
  for (const repeated of ["Иванов Илья Игоревич\tIlya Ivanov","Белов Пётр\tPetr Belov\t\t\tIVAN","Белов Пётр\tPetr Belov\t\t\t\t~Ivan_Ivanov1"]) {
    const result = create(row.join("\t")+"\n"+repeated);
    assert.deepEqual(result.drafts,[]);
    assert.match(result.errors[0],/Row 2 .*Row 1/);
  }
});

test("Reject empty or malformed rows, extra fields and invalid identifiers", () => {
  for (const input of ["",columns.join(","),row.join(",")+",extra",row.slice(0,2).join(",")+',,"open',
    "name_ru,name_en,email\nИванов Иван,Ivan Ivanov,advisor",row.with(2,"unknown"),row.with(4,"https://github.com/x"),
    row.with(5,"not-a-profile"),row.with(1,"Ivan ../malformed"),row.with(0,"Ivan Ivanov")]) {
    assert(create(input).errors.length, String(input));
  }
});
