// Runs the built page engine in Node, with the model file that the page loads.
//   make web && node web/test.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import createModule from "../build/web/engine.js";

const { Engine } = await createModule();
const engine = new Engine(await readFile(new URL("../build/web/stories.txt", import.meta.url), "utf8"));
const info = engine.info();
const best = (text) => {
  const { next, error } = engine.analyze(text, 0, 0);
  assert.equal(error, undefined);
  return info.words[next.indexOf(1)];
};

// "black" and "key" were never together in the training stories (see stories::held_out).
const story = "omar bought a black key . he put the key in the drawer . lina wanted the key . she looked in the";
assert.equal(best("omar bought a black key ."), "he");
assert.equal(best("omar bought a black key . he put the"), "key");
assert.equal(best(story), "drawer");
assert.equal(best(`${story} drawer . she found the`), "black");

const result = engine.analyze("Sara found a red ball.", 0.8, 5);
assert.deepEqual(result.words, ["sara", "found", "a", "red", "ball", "."]);
assert.equal(result.attention.length, info.layers);
assert.equal(result.attention[0].length, info.heads);
for (const row of result.attention.flat(2)) assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-9);
assert.equal(result.next.filter((share) => share > 0).length, 5);

const finished = engine.generate("sara found", 48, 0.8, 5, 1).text;
assert.ok(finished.startsWith("sara found a ") && finished.endsWith(info.end));
assert.equal(finished, engine.generate("sara found", 48, 0.8, 5, 1).text, "the same seed gives the same story");

assert.match(engine.analyze("sara found a dragon", 1, 0).error, /Unknown word: "dragon"/);
assert.match(engine.analyze("  ", 1, 0).error, /at least one word/);
assert.match(engine.analyze("the ".repeat(49), 1, 0).error, /too long/);

engine.useTrained(false);
const random = engine.analyze("omar bought a black key . he put the", 1, 0);
assert.ok(Math.max(...random.next) < 0.9);
engine.useTrained(true);
assert.equal(best("omar bought a black key . he put the"), "key");
console.log("All page engine checks passed");
