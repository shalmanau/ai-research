/* Exercise both controls, every record and all states in the offline listing demo. */
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const markup = fs.readFileSync(process.argv[2] || "listing_demo.html", "utf8");
const script = markup.match(/<script>([\s\S]*?)<\/script>/)[1];
const state = {};
for (const id of markup.matchAll(/\bid="([^"]+)"/g)) {
  state[id[1]] = {addEventListener: (_, action) => {state[id[1]].action = action}};
}
for (const id of ["field", "claim"]) {
  const block = markup.match(new RegExp('<select id="' + id + '">(.*?)</select>'))[1];
  state[id].values = [...block.matchAll(/value="([^"]+)"/g)].map(x => x[1]);
  state[id].value = state[id].values[0];
}
vm.runInNewContext(script, {document: {getElementById: key => state[key]}}, {timeout: 3000});
assert.equal(state.outcome.className, "no_data");
const samples = [];
for (const field of state.field.values) for (const claim of state.claim.values) {
  Object.entries({field, claim}).forEach(([k, v]) => state[k].value = v);
  state.claim.action();
  for (const k of ["heading", "source", "reason", "answer", "risk"]) {
    const content = state[k].textContent || "";
    assert.ok(content.length > 3 && !/NaN|undefined|Infinity/.test(content));
  }
  assert.equal(JSON.parse(state.source.textContent).WiFi, field === "absent" ? null : field);
  assert.equal(state.outcome.className, field === "absent" ? "no_data" :
      (field === "free") === (claim === "affirm") ? "match" : "conflict");
  assert.ok(Number.isFinite(Number(state.risk.textContent.replace(",", "."))));
  const headline = state.heading.textContent;
  state.field.action();
  assert.equal(state.heading.textContent, headline);
  samples.push([field, claim, state.outcome.className, state.risk.textContent]);
}
assert.equal(samples.length, 6);
console.log("Verified all settings in listing_demo.html", samples);
