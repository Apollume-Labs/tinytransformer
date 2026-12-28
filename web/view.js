// Draws the results. Words are always set as text, never as HTML.

const GROUND = [22, 22, 24];
const NORMAL = [242, 242, 240];
const CHOSEN = [255, 90, 31];

export function element(name, properties = {}, ...children) {
  const node = Object.assign(document.createElement(name), properties);
  node.append(...children);
  return node;
}

export function percent(share) {
  const value = share * 100;
  if (value > 0 && value < 1) return "<1%";
  if (value > 99 && value < 100) return ">99%";
  return `${Math.round(value)}%`;
}

function color(share, chosen) {
  const to = chosen ? CHOSEN : NORMAL;
  return `rgb(${GROUND.map((from, i) => Math.round(from + (to[i] - from) * share)).join(" ")})`;
}

export function drawHeads(target, layers, heads, chosen, onChoose) {
  target.replaceChildren(
    ...Array.from({ length: layers }, (_, layer) =>
      element("div", {}, element("span", { textContent: `Layer ${layer + 1}` }),
        ...Array.from({ length: heads }, (_, head) => {
          const button = element("button", { type: "button", textContent: `Head ${head + 1}` });
          button.setAttribute("aria-label", `Layer ${layer + 1}, head ${head + 1}`);
          button.setAttribute("aria-pressed", String(layer === chosen.layer && head === chosen.head));
          button.addEventListener("click", () => onChoose({ layer, head }));
          return button;
        }))));
}

export function drawMap(target, words, weights, row, onChoose) {
  const grid = element("div", { className: "map" });
  // Long stories get smaller cells. Below 14 px the map scrolls sideways.
  grid.style.gridTemplateColumns = `68px repeat(${words.length}, minmax(14px, 88px))`;
  grid.style.gridAutoRows = `minmax(${words.length <= 12 ? 44 : 28}px, auto)`;
  words.forEach((word, i) => {
    const label = element("button", { type: "button", textContent: word });
    label.setAttribute("aria-pressed", String(i === row));
    label.setAttribute("aria-label", `Word ${i + 1}: ${word}`);
    label.addEventListener("click", () => onChoose(i));
    grid.append(label);
    words.forEach((earlier, j) => {
      const cell = element("i");
      if (j <= i) {
        cell.style.background = color(weights[i][j], i === row);
        cell.title = `${word} looks at ${earlier}: ${percent(weights[i][j])}`;
        cell.addEventListener("click", () => onChoose(i));
      }
      grid.append(cell);
    });
  });
  grid.append(element("span"), ...words.map((word) => element("span", { className: "column", textContent: word })));
  target.replaceChildren(grid);
}

// “the” (word 9) looks most at “ball” (word 5, 90%), ...
export function describeRow(words, weights, row) {
  const best = weights[row]
    .map((share, i) => ({ share, i }))
    .sort((a, b) => b.share - a.share)
    .slice(0, 3)
    .filter(({ share }) => share >= 0.01)
    .map(({ share, i }) => `“${words[i]}” (word ${i + 1}, ${percent(share)})`);
  return `“${words[row]}” (word ${row + 1}) looks most at ${best.join(", ")}.`;
}

export function drawNext(target, vocabulary, end, probabilities, onChoose) {
  const best = probabilities
    .map((share, id) => ({ share, word: vocabulary[id] }))
    .filter(({ share }) => share > 0)
    .sort((a, b) => b.share - a.share)
    .slice(0, 6);
  target.replaceChildren(...best.map(({ share, word }) => {
    const bar = element("i");
    bar.style.setProperty("--share", `${share * 100}%`);
    const name = word === end ? "(end)" : word;
    const button = element("button", { type: "button" },
      element("b", { textContent: name }), bar, element("small", { textContent: percent(share) }));
    button.addEventListener("click", () => onChoose(word));
    return button;
  }));
}
