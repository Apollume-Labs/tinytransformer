import createModule from "./engine.js";
import { describeRow, drawHeads, drawMap, drawNext } from "./view.js";

const STORIES = [
  "sara found a red ball . she put the",
  "omar bought a black key . he put the key in the drawer . lina wanted the key . she looked in the",
  "emma had a green hat . she put the hat on the chair . tom wanted the hat . he looked on the chair . he found the",
  "leo found a white cup . he put the cup on the shelf . sara wanted the",
];

const $ = (id) => document.getElementById(id);
const status = $("status");
let engine;
let info;
let analysis;
let story = 0;
const state = { text: STORIES[0], layer: 0, head: 0, row: 0 };

const settings = () => [Number($("temperature").value), Number($("top-k").value)];
const isFinished = () => analysis.words.includes(info.end);

function showError(message) {
  $("message").textContent = message;
}

// Without a valid text there is nothing to choose or to add.
function blockAdding(reason) {
  $("next").replaceChildren(reason);
  document.querySelector("#prompt .primary").disabled = true;
  $("finish").disabled = true;
}

function drawSettings() {
  $("temperature-value").textContent = Number($("temperature").value).toFixed(1);
  const count = Number($("top-k").value);
  $("top-k-value").textContent = count === 1 ? "1 word" : `${count} words`;
}

// Runs the model on the text and draws everything. With a wrong text, the map of the last good
// text stays, faded.
function run({ keepRow = false, typing = false } = {}) {
  drawSettings();
  const result = engine.analyze(state.text, ...settings());
  $("map").classList.toggle("old", Boolean(result.error));
  $("reading").classList.toggle("old", Boolean(result.error));
  if (result.error) {
    blockAdding("Correct the text to see the next word.");
    const known = result.error.startsWith("Unknown word");
    // While a word is being typed it is not in the list yet, so the message waits until the field is left.
    if (typing) showError("");
    else showError(known ? `${result.error}. The list at the end of the page has every word the model knows.` : result.error);
    return false;
  }
  showError("");
  analysis = result;
  if (!keepRow || state.row >= analysis.words.length) state.row = analysis.words.length - 1;
  draw();
  return true;
}

function draw() {
  const weights = analysis.attention[state.layer][state.head];
  const finished = isFinished();
  const full = analysis.words.length >= info.maxTokens;
  drawHeads($("heads"), info.layers, info.heads, state, (choice) => {
    Object.assign(state, choice);
    redrawKeepingFocus($("heads"), draw);
  });
  $("reading").textContent = describeRow(analysis.words, weights, state.row);
  drawMap($("map"), analysis.words, weights, state.row, (row) => {
    state.row = row;
    redrawKeepingFocus($("map"), draw);
  });
  if (finished || full) {
    blockAdding(finished ? "The story has ended." : "The story has reached the longest length.");
    return;
  }
  document.querySelector("#prompt .primary").disabled = false;
  $("finish").disabled = false;
  drawNext($("next"), info.words, info.end, analysis.next, (word) => {
    setText(`${state.text.trim()} ${word}`);
    keepFocusInReach($("next").querySelector("button"));
  });
}

// The button that was used can be gone or disabled now. Without this, the keyboard starts at the top again.
function keepFocusInReach(first) {
  if (document.activeElement === document.body || document.activeElement.disabled) (first ?? $("another")).focus();
}

// The buttons are made again on each draw, so the focus is put back on the same one.
function redrawKeepingFocus(container, redraw) {
  const index = [...container.querySelectorAll("button")].indexOf(document.activeElement);
  const left = $("map").scrollLeft;
  redraw();
  $("map").scrollLeft = left;
  if (index >= 0) container.querySelectorAll("button")[index]?.focus({ preventScroll: true });
}

function setText(text) {
  state.text = text;
  $("text").value = text;
  return run();
}

function generate(count) {
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  const result = engine.generate(state.text, count, ...settings(), seed);
  if (result.error) run(); // shows the same error, with help
  else setText(result.text);
  keepFocusInReach();
}

// A story opens on the head that explains the most: where the last word looks hardest at an
// earlier copy of the word that the model wants to say next.
function openStory(text) {
  state.text = text;
  const { attention, words, next } = engine.analyze(text, ...settings());
  const wanted = info.words[next.indexOf(Math.max(...next))];
  let best = 0;
  attention.forEach((heads, layer) => heads.forEach((rows, head) => {
    const share = rows.at(-1).reduce((sum, value, i) => sum + (words[i] === wanted ? value : 0), 0);
    if (share > best) {
      best = share;
      Object.assign(state, { layer, head });
    }
  }));
  setText(text);
}

function connect() {
  $("prompt").addEventListener("submit", (event) => {
    event.preventDefault();
    generate(1);
  });
  $("text").addEventListener("input", (event) => {
    state.text = event.target.value;
    run({ typing: true });
  });
  $("text").addEventListener("change", () => run());
  $("finish").addEventListener("click", () => generate(info.maxTokens));
  $("another").addEventListener("click", () => {
    story = (story + 1) % STORIES.length;
    openStory(STORIES[story]);
  });
  for (const id of ["temperature", "top-k"]) $(id).addEventListener("input", () => run({ keepRow: true }));
  for (const radio of document.getElementsByName("weights")) {
    radio.addEventListener("change", () => {
      engine.useTrained(radio.value === "trained");
      run({ keepRow: true });
    });
  }
}

async function start() {
  const [module, model] = await Promise.all([
    createModule(),
    fetch("stories.txt").then((response) => {
      if (!response.ok) throw new Error(`stories.txt: ${response.status}`);
      return response.text();
    }),
  ]);
  engine = new module.Engine(model);
  info = engine.info();
  // A reload can keep the old choice of the browser, so the engine follows the page.
  engine.useTrained(document.querySelector("[name=weights]:checked").value === "trained");
  $("fact-weights").textContent = info.weights.toLocaleString("en");
  $("fact-shape").textContent = `${info.layers} layers with ${info.heads} attention heads each`;
  $("vocabulary").textContent = info.words.filter((word) => word !== info.end).join(", ");
  connect();
  openStory(STORIES[story]);
  status.hidden = true;
  $("tool").hidden = false;
}

start().catch((error) => {
  console.error(error);
  status.textContent = "The model could not be loaded. Reload the page, or use a newer browser.";
});
