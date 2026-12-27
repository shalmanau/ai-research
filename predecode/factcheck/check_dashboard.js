/* Run the local reader's data and event logic offline without a browser. */
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const markup = fs.readFileSync(process.argv[2] || "dashboard.html", "utf8");
const script = markup.match(/<script>([\s\S]*?)<\/script>/)[1];
const state = {};
for (const id of markup.matchAll(/\bid="([^"]+)"/g)) {
  state[id[1]] = {addEventListener: (_, action) => {state[id[1]].action = action}};
}
for (const key of ["task", "model", "goal", "limit"]) {
  const block = markup.match(new RegExp('<select id="' + key + '">(.*?)</select>'))[1];
  state[key].values = [...block.matchAll(/value="([^"]+)"/g)].map(x => x[1]);
  state[key].value = state[key].values[0];
}
const ctx = {document: {getElementById: key => state[key]}};
vm.runInNewContext(script, ctx, {timeout: 3000});
let n = 0;
for (const task of state.task.values) for (const model of state.model.values)
for (const goal of state.goal.values) for (const limit of state.limit.values) {
  Object.entries({task, model, goal, limit}).forEach(([k, v]) => state[k].value = v);
  state.limit.action();
  for (const k of ["heading", "counts", "bars", "difference", "explain", "other"]) {
    const content = state[k].textContent || state[k].innerHTML || "";
    assert.ok(content.length > 10 && !/NaN|undefined|Infinity/.test(content));
  }
  for (const width of state.bars.innerHTML.matchAll(/width:([-0-9.]+)%/g)) {
    assert.ok(Number(width[1]) >= 0 && Number(width[1]) <= 100);
  }
  n++;
}
assert.equal(n,144);
console.log("Dashboard selections verified", n);
