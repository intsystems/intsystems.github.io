import assert from "node:assert/strict";
import test from "node:test";
import {winterTheme} from "../src/lib/winter.ts";

test("The winter switch overrides the whole Moscow calendar", () => {
  for (const [date, snow, holidays] of [
    ["2027-11-30", false, false],
    ["2027-12-01", true, true],
    ["2028-01-14", true, true],
    ["2028-01-15", true, false],
    ["2028-02-29", true, false],
    ["2028-03-01", false, false],
  ]) {
    assert.deepEqual(winterTheme(true, date), {snow, holidays}, date);
    assert.deepEqual(winterTheme(false, date), {snow:false, holidays:false}, date);
  }
});
