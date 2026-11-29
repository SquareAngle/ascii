"use strict";

const examples = window.ASCII_GALLERY;
const byId = (id) => document.getElementById(id);
const categoryControl = byId("category");
const collectionControl = byId("collection");
const initialId = window.location.hash.slice(1);
const sortControl = byId("sort");
const searchControl = byId("search");
const variantControl = byId("variant");
const list = byId("example-list");
const stages = byId("conversion-stages");
const asciiBoard = byId("ascii-art");
const asciiText = byId("ascii-text");
const asciiExpand = byId("expand-ascii");
const view = {
  examples: [],
  selected: null,
  run: null,
  vectorMode: "fitted",
  asciiMode: "final",
  asciiExpanded: null,
};
const number = new Intl.NumberFormat();
byId("collection-control").hidden = !examples.some((example) => example.group === "photo");

function updateCategories() {
  const selected = categoryControl.value;
  const matching = examples.filter((example) => !collectionControl.value || example.group === collectionControl.value);
  const categories = [...new Set(matching.map((example) => example.category))].sort();
  categoryControl.replaceChildren(new Option("All categories", ""),
    ...categories.map((category) => new Option(category, category)));
  categoryControl.value = categories.includes(selected) ? selected : "";
}

function sketch({ size, paths, image }, title, thumbnail = false) {
  if (image) {
    const raster = new Image();
    raster.src = image;
    raster.alt = thumbnail ? "" : title;
    if (thumbnail) raster.loading = "lazy";
    return raster;
  }

  const canvas = document.createElement("canvas");
  canvas.width = thumbnail ? 88 : 660;
  canvas.height = thumbnail ? 86 : 550;
  if (thumbnail) {
    canvas.setAttribute("aria-hidden", "true");
  } else {
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", title);
  }
  const drawing = canvas.getContext("2d");
  const [width, height] = size;
  const margin = thumbnail ? 9 : 43;
  const scale = Math.min((canvas.width - margin * 2) / width, (canvas.height - margin * 2) / height);
  drawing.translate((canvas.width - width * scale) / 2, (canvas.height - height * scale) / 2);
  drawing.scale(scale, scale);
  drawing.lineWidth = (thumbnail ? 2.7 : 4.4) / scale;
  drawing.strokeStyle = "#202433";
  drawing.fillStyle = drawing.strokeStyle;
  drawing.lineCap = "round";
  drawing.lineJoin = "round";
  for (const [[x, y], ...rest] of paths) {
    drawing.beginPath();
    if (rest.length === 0) {
      drawing.arc(x, y, drawing.lineWidth / 2, 0, Math.PI * 2);
      drawing.fill();
    } else {
      drawing.moveTo(x, y);
      for (const [nextX, nextY] of rest) drawing.lineTo(nextX, nextY);
      drawing.stroke();
    }
  }
  return canvas;
}

function dimensions(run) {
  return `${run.columns} × ${run.rows}`;
}

function textElement(tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function exampleItem(example) {
  const item = document.createElement("li");
  const button = textElement("button", "", "example-button");
  button.type = "button";
  button.dataset.example = example.id;
  const thumbnail = textElement("span", "", "thumbnail");
  thumbnail.append(sketch(example.original, "", true));
  const label = document.createElement("span");
  label.append(textElement("span", example.title, "example-name"));
  const kind = example.group === "real" ? "Quick, Draw!" : example.category;
  if (kind !== example.title) label.append(textElement("span", kind, "example-kind"));
  button.append(thumbnail, label, textElement("span", dimensions(example.runs[0]), "example-grid"));
  button.addEventListener("click", () => selectExample(example));
  item.append(button);
  return item;
}

const sortExamples = {
  category: (a, b) => a.category.localeCompare(b.category) || a.title.localeCompare(b.title),
  name: (a, b) => a.title.localeCompare(b.title),
  score: (a, b) => a.runs[0].final_score - b.runs[0].final_score,
  gain: (a, b) => scoreDrop(b) - scoreDrop(a),
};

function scoreDrop(example) {
  const run = example.runs[0];
  return run.initial_score - run.final_score;
}

function filterExamples(preferred = view.selected?.id) {
  const query = searchControl.value.trim().toLowerCase();
  view.examples = examples.filter((example) => {
    const isCategory = !categoryControl.value || example.category === categoryControl.value;
    const isCollection = !collectionControl.value || example.group === collectionControl.value;
    const terms = [example.title, example.category, example.sample, example.notes ?? "",
      ...example.runs.map((run) => run.label ?? ""),
      example.group === "real" ? "Quick, Draw!" : ""].join(" ").toLowerCase();
    return isCategory && isCollection && terms.includes(query);
  });
  const compare = sortExamples[sortControl.value];
  if (compare) view.examples.sort(compare);
  list.replaceChildren(...view.examples.map(exampleItem));
  list.scrollTop = 0;
  const count = view.examples.length;
  byId("results-count").textContent = count === examples.length ? `${count} total` : `${count} of ${examples.length}`;
  const selected = view.examples.find((example) => example.id === preferred) ?? view.examples[0];
  if (selected) {
    selectExample(selected);
  } else {
    view.selected = null;
    view.run = null;
    byId("example-detail").hidden = true;
    byId("empty-state").hidden = false;
  }
}

const experimentNames = {
  "local-only": "Local deformation only",
  "printed-acceptance": "Printed acceptance",
  "printed-accessibility-weights": "Printed distance weights",
  "printed-relative-length": "Printed length penalty",
  "printed-temperature": "Printed temperature",
  "geometric-cooling": "Geometric cooling",
  "uniform-radius": "Uniform proposal radius",
};

function runLabel(run) {
  if (run.label) return run.label;
  if (run.variant === "main") return `Baseline · ${dimensions(run)}`;
  if (run.variant.startsWith("sweep-")) return `${dimensions(run)} · Seed ${run.seed}`;
  return experimentNames[run.variant] ?? run.variant;
}

function selectExample(example) {
  const changed = view.selected !== example;
  view.selected = example;
  if (changed) {
    view.vectorMode = example.runs[0].sketch ? "sketch" : "fitted";
    view.asciiMode = "final";
    variantControl.replaceChildren(...example.runs.map((run) => new Option(runLabel(run), run.variant)));
    view.run = example.runs[0];
    byId("variant-control").hidden = example.runs.length < 2;
    byId("example-title").textContent = example.title;
    const category = byId("example-category");
    category.textContent = example.category;
    category.hidden = example.category === example.title;
    const description = byId("example-description");
    description.textContent = example.notes ?? "";
    description.hidden = !example.notes;
    const isPhoto = example.group === "photo";
    byId("original-heading").textContent = isPhoto ? "Source image" : "Original";
    byId("source-format").textContent = isPhoto ? "" : example.original.image ? "Raster sketch" : "Stroke drawing";
    byId("original-art").replaceChildren(sketch(example.original, `Original image for ${example.title}`));
    renderSourceCredit(example);
  }
  byId("example-detail").hidden = false;
  byId("empty-state").hidden = true;
  const index = view.examples.indexOf(example);
  byId("previous").disabled = index < 1;
  byId("next").disabled = index >= view.examples.length - 1;
  byId("position").textContent = `${index + 1} / ${view.examples.length}`;
  for (const button of list.querySelectorAll("button")) {
    const active = button.dataset.example === example.id;
    if (active) {
      button.setAttribute("aria-current", "true");
      keepVisible(button);
    } else {
      button.removeAttribute("aria-current");
    }
  }
  if (window.location.hash !== `#${example.id}`) {
    try {
      window.history.replaceState(null, "", `#${example.id}`);
    } catch {
      window.location.hash = example.id;
    }
  }
  renderRun();
}

function keepVisible(button) {
  const row = button.getBoundingClientRect();
  const bounds = list.getBoundingClientRect();
  if (row.top < bounds.top) list.scrollTop -= bounds.top - row.top;
  if (row.bottom > bounds.bottom) list.scrollTop += row.bottom - bounds.bottom;
}

function renderSourceCredit(example) {
  const credit = byId("source-credit");
  credit.replaceChildren();
  if (example.group === "real") {
    const source = textElement("a", "Quick, Draw! Dataset");
    source.href = "https://github.com/googlecreativelab/quickdraw-dataset";
    const license = textElement("a", "CC BY 4.0");
    license.href = example.license;
    credit.append(source, ` by Google and its players · Sample ${example.sample} · `, license);
    if (!example.recognized) credit.append(" · The game did not recognize this drawing.");
  } else if (example.group === "photo") {
    const source = textElement("a", example.source_name);
    source.href = example.source;
    credit.append("Source image · ", source);
  } else if (example.source) {
    const source = textElement("a", "Paper reference");
    source.href = example.source;
    credit.append("Original project drawing · ", source);
  } else {
    credit.textContent = "Original project drawing";
  }
}

function duration(seconds) {
  return seconds < 0.1 ? `${(seconds * 1000).toFixed(1)} ms` : `${seconds.toFixed(2)} s`;
}

function renderRun() {
  const run = view.run;
  byId("dimensions").textContent = dimensions(run);
  byId("iterations").textContent = number.format(run.iterations);
  byId("score").textContent = run.final_score.toFixed(4);
  byId("initial-score").textContent = run.initial_score.toFixed(4);
  byId("accepted").textContent = number.format(run.accepted);
  byId("best-iteration").textContent = number.format(run.best_iteration);
  byId("seed").textContent = number.format(BigInt(run.seed));
  byId("runtime").textContent = duration(run.runtime_seconds);
  byId("generation-summary").hidden = !run.generation;
  if (run.generation) {
    byId("generation-runtime").textContent = duration(run.generation.wall_seconds);
    byId("generation-runtime").title = run.generation.timing_note ?? "";
  }
  const stopLabels = { patience: "Patience reached", budget: "Proposal budget reached", empty: "Empty sketch" };
  byId("stopping").textContent = stopLabels[run.stopping_reason] ?? run.stopping_reason;
  byId("stopping").title = run.stopping_reason === "patience" ?
    `No improvement for ${number.format(run.patience)} proposals` : "";
  const metadata = byId("run-metadata");
  metadata.href = run.metadata;
  metadata.textContent = run.metadata_filename ? "Download JSON" : "View JSON";
  if (run.metadata_filename) {
    metadata.download = run.metadata_filename;
  } else {
    metadata.removeAttribute("download");
  }
  renderVector();
  renderAscii();
}

function renderVector() {
  const sketchMode = view.vectorMode === "sketch" && view.run.sketch;
  const isFitted = view.vectorMode === "fitted";
  byId("sketch").hidden = !view.run.sketch;
  for (const mode of ["sketch", "fitted", "deformed"]) {
    byId(mode).setAttribute("aria-pressed", mode === view.vectorMode);
  }
  if (sketchMode) {
    byId("vector-heading").textContent = "Sketch";
    byId("vector-art").replaceChildren(sketch(view.run.sketch, `Sketch of ${view.selected.title}`));
    return;
  }
  const { geometry } = view.run;
  const vertices = isFitted ? geometry.initial_vertices : geometry.final_vertices;
  const paths = geometry.paths.map((indices) => indices.map((index) => vertices[index]));
  byId("vector-heading").textContent = isFitted ? "Vectorized" : "Deformed";
  const title = `${isFitted ? "Fitted vectors" : "Deformed vectors"} for ${view.selected.title}`;
  byId("vector-art").replaceChildren(sketch({ size: geometry.size, paths }, title));
}

function fitAsciiText() {
  if (!view.run || asciiBoard.clientWidth === 0) return;
  const { columns, rows } = view.run;
  const widthFit = (asciiBoard.clientWidth - 30) / (columns * 0.601);
  const expanded = stages.classList.contains("stages-expanded");
  const size = expanded ? Math.max(12, Math.min(24, widthFit))
    : Math.max(1, Math.min(29, widthFit, (asciiBoard.clientHeight - 30) / rows));
  asciiText.style.fontSize = `${size.toFixed(2)}px`;
}

function updateAsciiLayout() {
  const expanded = view.asciiExpanded ?? (view.run.columns >= 64);
  stages.classList.toggle("stages-expanded", expanded);
  asciiExpand.textContent = expanded ? "Collapse pane" : "Expand pane";
  asciiExpand.setAttribute("aria-expanded", expanded);
  fitAsciiText();
}

function renderAscii() {
  const isInitial = view.asciiMode === "initial";
  asciiText.textContent = view.run[view.asciiMode];
  asciiText.setAttribute("aria-label", `${isInitial ? "Initial" : "Final"} ASCII text for ${view.selected.title}`);
  byId("initial").setAttribute("aria-pressed", isInitial);
  byId("final").setAttribute("aria-pressed", !isInitial);
  byId("copy-status").textContent = "";
  asciiBoard.scrollLeft = 0;
  updateAsciiLayout();
}

function step(direction) {
  const index = view.examples.indexOf(view.selected);
  const target = view.examples[index + direction];
  if (target) selectExample(target);
}

async function copyAscii() {
  const text = view.run[view.asciiMode];
  let copied = false;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      // Local file pages may need the selection-based clipboard API.
    }
  }
  if (!copied) {
    const field = document.createElement("textarea");
    field.className = "sr-only";
    field.value = text;
    document.body.append(field);
    field.select();
    try {
      copied = document.execCommand("copy");
    } catch {
      // Keep the exact text selectable when clipboard access is unavailable.
    } finally {
      field.remove();
    }
    byId("copy").focus();
  }
  if (copied) {
    byId("copy-status").textContent = "Copied.";
  } else {
    const range = document.createRange();
    range.selectNodeContents(asciiText);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    byId("copy-status").textContent = "ASCII selected. Copy from the browser menu.";
  }
}

function downloadAscii() {
  const file = new Blob([view.run[view.asciiMode]], { type: "text/plain;charset=us-ascii" });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.download = `${view.selected.id}-${view.run.variant}-${view.asciiMode}.txt`;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

searchControl.addEventListener("input", () => filterExamples());
categoryControl.addEventListener("change", () => filterExamples());
collectionControl.addEventListener("change", () => {
  updateCategories();
  filterExamples();
});
sortControl.addEventListener("change", () => filterExamples());
variantControl.addEventListener("change", () => {
  view.run = view.selected.runs.find((run) => run.variant === variantControl.value);
  renderRun();
});
byId("previous").addEventListener("click", () => step(-1));
byId("next").addEventListener("click", () => step(1));
byId("clear-filters").addEventListener("click", () => {
  searchControl.value = "";
  categoryControl.value = "";
  collectionControl.value = "";
  updateCategories();
  filterExamples();
  searchControl.focus();
});
for (const mode of ["sketch", "fitted", "deformed"]) {
  byId(mode).addEventListener("click", () => {
    view.vectorMode = mode;
    renderVector();
  });
}
for (const mode of ["initial", "final"]) {
  byId(mode).addEventListener("click", () => {
    view.asciiMode = mode;
    renderAscii();
  });
}
byId("copy").addEventListener("click", copyAscii);
byId("download").addEventListener("click", downloadAscii);
asciiExpand.addEventListener("click", () => {
  view.asciiExpanded = !stages.classList.contains("stages-expanded");
  updateAsciiLayout();
});

new ResizeObserver(fitAsciiText).observe(asciiBoard);
const initialExample = examples.find((example) => example.id === initialId) ?? examples[0];
if (initialExample?.group === "photo") {
  collectionControl.value = "photo";
}
updateCategories();
filterExamples(initialId);
