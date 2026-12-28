(() => {
  const periods = [...document.querySelectorAll('.archive-period')];
  const filter = document.querySelector('.archive-filter');
  const input = filter.querySelector('input');
  const ru = document.documentElement.lang === 'ru';

  function prepare(period) {
    if (!period.open || period.querySelector('.row-toggle')) return;
    for (const row of period.querySelectorAll('tbody tr')) {
      const button = document.createElement('button');
      button.className = 'row-toggle';
      button.setAttribute('aria-expanded', 'false');
      button.setAttribute('aria-label', (ru ? 'Подробнее — ' : 'Details — ') + row.cells[0].textContent);
      row.cells[0].prepend(button);
    }
  }
  for (const period of periods) {
    prepare(period);
    period.addEventListener('toggle', () => prepare(period));
  }
  document.addEventListener('click', event => {
    const button = event.target.closest('.row-toggle');
    if (button) button.setAttribute('aria-expanded', String(button.getAttribute('aria-expanded') !== 'true'));
  });

  let saved;
  const text = new WeakMap();
  function searchArchive() {
    const words = input.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    if (words.length && !saved) saved = periods.map(period => period.open);
    let count = 0;
    periods.forEach((period, i) => {
      const before = count;
      for (const group of period.querySelectorAll('section')) {
        const start = count;
        for (const row of group.querySelectorAll('tbody tr')) {
          if (!text.has(row)) text.set(row, [period.querySelector('h3').textContent, row.dataset.names,
            ...Array.from(row.cells, cell => cell.textContent)].join(' ').toLowerCase());
          row.hidden = !words.every(word => text.get(row).includes(word));
          if (!row.hidden) count++;
        }
        group.hidden = start === count;
      }
      period.hidden = before === count;
      if (saved) period.open = words.length ? !period.hidden : saved[i];
    });
    if (!words.length) saved = undefined;
    filter.querySelector('output').textContent = words.length ? (ru ? 'Найдено работ — ' : 'Matches — ') + count : '';
  }
  filter.hidden = false;
  input.addEventListener('input', searchArchive);

  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    const period = target?.closest('.archive-period');
    if (!period) return;
    if (input.value) {
      input.value = '';
      searchArchive();
    }
    period.open = true;
    prepare(period);
    target.scrollIntoView();
  }
  window.addEventListener('hashchange', reveal);
  window.addEventListener('pageshow', reveal);
})();
