document.addEventListener('DOMContentLoaded', () => {
  const ru = document.documentElement.lang === 'ru';
  function measure(wrapper) {
    const end = wrapper.scrollWidth - wrapper.clientWidth;
    wrapper.classList.toggle('has-more', end - wrapper.scrollLeft > 1);
    wrapper.classList.toggle('has-before', wrapper.scrollLeft > 1);
    if (end > 1) wrapper.tabIndex = 0;
    else wrapper.removeAttribute('tabindex');
  }
  const observer = new ResizeObserver(entries => {
    for (const {target} of entries) measure(target.closest('.table-scroll'));
  });
  const headings = [];
  let index = 0;
  for (const table of document.querySelectorAll('main :is(h1,h2,h3,h4,table)')) {
    if (table.tagName !== 'TABLE') {
      headings.length = Number(table.tagName[1]);
      headings[headings.length - 1] = table.textContent.trim();
      continue;
    }
    if (table.closest('.table-scroll') || table.dataset.noScroll === 'true') continue;
    const wrapper = document.createElement('div');
    wrapper.className = 'table-scroll';
    const name = table.getAttribute('aria-label') || table.caption?.textContent || headings.filter(Boolean).slice(-2).join(' · ');
    wrapper.setAttribute('role', 'region');
    wrapper.setAttribute('aria-label', [ru ? 'Таблица' : 'Table', ++index, name].join(' '));
    const heading = table.previousElementSibling;
    if (heading?.matches('h3#conferences, h3#journals')) {
      const details = document.createElement('details');
      details.className = 'data-table directory';
      const summary = document.createElement('summary');
      const search = document.createElement('input');
      search.type = 'search';
      search.placeholder = (ru ? 'Поиск — ' : 'Search — ') + heading.textContent;
      search.setAttribute('aria-label', search.placeholder);
      const status = document.createElement('output');
      search.addEventListener('input', () => {
        const words = search.value.toLowerCase().trim().split(/\s+/);
        let count = 0;
        for (const row of table.tBodies[0].rows) {
          const label = row.textContent.toLowerCase();
          row.hidden = !words.every(word => label.includes(word));
          if (!row.hidden) count++;
        }
        status.textContent = String(count);
      });
      heading.before(details);
      summary.append(heading);
      details.append(summary, search, status, table);
      if (location.hash === '#' + heading.id) details.open = true;
    }
    table.before(wrapper);
    wrapper.append(table);
    if (table.matches('.archive-period table, .course-materials, .timetable, .roster, .directory table')) {
      wrapper.classList.add('stacked');
      const labels = Array.from(table.tHead?.rows[0]?.cells ?? [], th => th.textContent);
      for (const row of table.tBodies[0]?.rows ?? []) {
        for (const cell of row.cells) {
          if (cell.colSpan === 1 && labels[cell.cellIndex]) cell.dataset.label = labels[cell.cellIndex];
        }
      }
    }
    observer.observe(wrapper);
    observer.observe(table);
    wrapper.addEventListener('scroll', () => measure(wrapper), {passive:true});
  }
});
