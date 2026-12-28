import test from "node:test";
import assert from "node:assert/strict";
import {checkCareer, checkEducation, directoryGroup, enrollment, localized, teachers, termIndex, submissionPrograms, checkSubmission} from "../src/lib/registry.ts";

const current = termIndex("fall_2026");

test("Active students need a start semester for the roster", () => {
  for (const level of ["bachelor","master"]) {
    assert.throws(() => checkEducation([{level}],current),/start semester/);
    assert.throws(() => checkEducation([{level,end:"spring_2027"}],current),/start semester/);
    assert.doesNotThrow(() => checkEducation([{level,start:"fall_2026"}],current));
  }
});

test("Education and teaching evolve independently", () => {
  const b = {level:"bachelor",start:"spring_2024",end:"spring_2025",outcome:"graduated"};
  const m = {level:"master",start:"fall_2025",end:"spring_2027",outcome:"graduated"};
  const p = {education:[b,m,{level:"phd",start:"fall_2027"}],degrees:[{degree:"phd",year:2031},{degree:"dsc",year:2045}]};
  assert.equal(enrollment(b,termIndex("spring_2024")).year,3);
  assert.equal(enrollment(b,termIndex("spring_2025")).year,4);
  assert.equal(enrollment(b,termIndex("fall_2025")).group,"alumni");
  assert.equal(enrollment(m,termIndex("fall_2026")).year,6);
  assert.equal(directoryGroup(p,termIndex("fall_2026"),false),undefined);
  assert.equal(directoryGroup(p,termIndex("fall_2026"),true),"gs");
  assert.equal(directoryGroup(p,termIndex("fall_2027"),true),"pgs");
  assert.equal(directoryGroup(p,termIndex("fall_2031"),true),"phd");
  assert.equal(directoryGroup(p,termIndex("fall_2045"),true),"dos");
});
test("Faculty terms are inclusive and degree dates follow their actual order", () => {
  const role = {role:"faculty",start:2021,end:2023};
  const next = {role:"faculty",start:2024};
  checkCareer({affiliations:[next,role,{role:"head",start:2022}]});
  assert.throws(() => checkCareer({affiliations:[role,{...next,start:2023}]}));
  assert.throws(() => checkCareer({affiliations:[next,{role:"faculty"}]}));
  const phd = {degree:"phd",year:2020};
  checkCareer({degrees:[{degree:"dsc",year:2025},phd]});
  assert.throws(() => checkCareer({degrees:[phd,phd]}));
  assert.throws(() => checkCareer({degrees:[phd,{degree:"dsc",year:2019}]}));
});

test("Submissions use the selected period and program-relative year", () => {
  const tracks = [
    {level:"bachelor",start:"spring_2024",end:"spring_2025",outcome:"graduated"},
    {level:"master",start:"fall_2025",end:"spring_2027",outcome:"graduated"},
    {level:"phd",start:"fall_2027"},
  ];
  assert.equal(submissionPrograms(tracks,"spring_2025").bachelor.year,4);
  assert.equal(submissionPrograms(tracks,"fall_2025").master.year,1);
  assert.equal(submissionPrograms(tracks,"spring_2027").master.year,2);
  assert.equal(submissionPrograms(tracks,"fall_2028").phd.year,2);
  assert.deepEqual(Object.keys(submissionPrograms(tracks,"2025")),["bachelor","master"]);
  assert.deepEqual(submissionPrograms(tracks,"spring_2023"),{});
});

test("Missing outcomes never imply graduation", () => {
  const t = {level:"bachelor",start:"spring_2024"};
  const now = termIndex("fall_2026");
  assert.equal(enrollment(t,now),undefined);
  assert.equal(enrollment({...t,end:"spring_2025",outcome:"left"},now),undefined);
  assert.throws(() => enrollment({...t,end:"spring_2023"},now));
  assert.throws(() => enrollment({...t,outcome:"graduated"},now));
});
test("Reject impossible study years in the registry", () => {
  for (const [level,bad] of [["master",1],["master",7],["bachelor",2],["bachelor",5]]) {
    assert.throws(() => checkEducation([{level,start:"fall_2028",start_course:bad}],current),/start_course/);
  }
  const master = {level:"master",start:"fall_2028",start_course:6};
  assert.equal(submissionPrograms([master],"spring_2029").master.year,2);
  assert.doesNotThrow(() => checkEducation([{level:"phd"}],current));
  assert.doesNotThrow(() => checkEducation([{level:"bachelor",end:"spring_2020",outcome:"graduated"}],current));
});

test("Keep successive programs, reject duplicate supervisors and simultaneous records at one level", () => {
  const first = {level:"master",start:"fall_2026",end:"spring_2027",supervisors:["one"]};
  const next = {level:"master",start:"spring_2027",supervisors:["two"]};
  assert.throws(() => checkEducation([first,next],current),/Overlapping master/);
  assert.throws(() => checkEducation([next,first],current),/Overlapping master/);
  assert.throws(() => checkEducation([{...first,supervisors:["one","one"]}],current),/Duplicate supervisor/);
  assert.doesNotThrow(() => checkEducation([first,{...next,start:"fall_2027"}],current));
  assert.doesNotThrow(() => checkEducation([first,{...next,level:"phd"}],current));
});

test("Only PhD reports require a manual year", () => {
  const master = [{level:"master",start:"fall_2026"}];
  assert.equal(checkSubmission(master,"spring_2027","master"),1);
  assert.throws(() => checkSubmission(master,"spring_2027","master",2));
  assert.throws(() => checkSubmission(master,"spring_2027","phd",1));
  assert.throws(() => checkSubmission([{level:"phd"}],"spring_2027","phd"));
  assert.equal(checkSubmission([{level:"phd"}],"spring_2027","phd",2),2);
});

test("A teacher with multiple responsibilities appears once", () => {
  assert.deepEqual(teachers({organizers:["a"],lecturers:["b","a"],assistants:["c"]}),["a","b","c"]);
});
test("Either language can be the original", () => {
  assert.equal(localized({ru:"X"},"en"),"X");
  assert.equal(localized({en:"Y"},"ru"),"Y");
});
