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
