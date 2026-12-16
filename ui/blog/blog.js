import { examples } from "./guidance.js";

const gallery = document.querySelector('.gallery');
const sample = gallery.querySelector('.sample');
const drawings = [...document.querySelectorAll('.drawings figure')];
const [previous, next] = gallery.querySelectorAll('button');
const samplePrompt = sample.querySelector("span");
const first = drawings.findIndex(figure => figure.querySelector("figcaption").textContent === samplePrompt.textContent);
let current = 0;

function showSample(offset) {
  current = (current + offset + drawings.length) % drawings.length;
  const drawing = drawings[(first + current) % drawings.length];
  sample.querySelector('pre').replaceWith(drawing.querySelector('pre').cloneNode(true));
  samplePrompt.textContent = drawing.querySelector('figcaption').textContent;
  sample.classList.toggle('butterfly', current === 0);
  gallery.querySelector('figcaption span').textContent = `${current + 1} / ${drawings.length}`;
}

previous.onclick = () => showSample(-1);
next.onclick = () => showSample(1);

// Play each example once as it comes into view. Leave replay and pausing to the reader.
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && 'IntersectionObserver' in window) {
  const clips = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      clips.unobserve(entry.target);
      entry.target.play().catch(() => {});
    }
  }, { threshold: 0.5 });
  document.querySelectorAll('video').forEach(video => clips.observe(video));
}

// Precomputed with the same checkpoint, prompt and seed across all six weights.
const subject = document.querySelector('#subject');
const slider = document.querySelector('#weight');
const grid = document.querySelector('#sample-grid');
const strengths = Object.keys(examples[0].drawings);
const observations = [
  'At 3, there’s a gap in the tower. At 5, we get a continuous outline and a shoreline. By 7, the repeated strokes in the sky start to obscure the outline.',
  'At 3, part of the wing is missing. At 5, we can make out all four wings and the body. At higher guidance strengths, the wings start to fill up with repeated characters.'
];

function showGuidance() {
  const example = examples[subject.selectedIndex];
  const strength = strengths[slider.value];
  grid.textContent = example.drawings[strength];
  grid.parentElement.setAttribute('aria-label', `ASCII sketch of ${example.prompt} at guidance ${strength}`);
  slider.setAttribute('aria-valuetext', strength);
  document.querySelector('#seed').textContent = 'seed ' + example.seed;
  document.querySelector('#observation').textContent = observations[subject.selectedIndex];
  document.querySelectorAll('.ticks button').forEach(button => {
    button.setAttribute('aria-pressed', String(button.textContent === strength));
  });
}

strengths.forEach((strength, i) => {
  const tick = document.createElement('button');
  tick.type = 'button';
  tick.textContent = strength;
  tick.setAttribute('aria-label', 'Guidance ' + strength);
  tick.onclick = () => { slider.value = i; showGuidance(); };
  document.querySelector('.ticks').append(tick);
});
subject.onchange = slider.oninput = showGuidance;
showGuidance();
