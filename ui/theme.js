// apply a saved theme before first paint, so the page doesn't flash the other one
  try { const t = localStorage.getItem('artscii-theme');
        if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t; } catch (e) {}

document.addEventListener("DOMContentLoaded", () => {
  const $ = id => document.getElementById(id);
  function currentTheme() {
    const t = document.documentElement.dataset.theme;
    if (t === 'light' || t === 'dark') return t;
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  function showTheme() {
    const t = currentTheme();
    document.querySelectorAll('#theme span').forEach(s => s.classList.toggle('on', s.dataset.t === t));
    $('theme').setAttribute('aria-pressed', String(t === 'dark'));
  }
  $('theme').onclick = () => {
    const t = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('artscii-theme', t); } catch (e) {}
    showTheme();
  };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', showTheme);
  showTheme();
});
