const nav = document.querySelector('[data-toc]');
if (nav && 'showPopover' in nav) {
  const headings = [...document.querySelector('[data-toc-content]').querySelectorAll(nav.dataset.headingSelector)]
    .filter(h => h.dataset.tocSkip !== 'true' && h.textContent.trim());
  if (headings.length) {
    assignMissingIds(headings);
    const list = nav.querySelector('[data-toc-list]');
    const trigger = document.createElement('button');
    trigger.className = 'toc-trigger';
    trigger.textContent = nav.getAttribute('aria-label');
    nav.id = 'contents';
    nav.popover = 'auto';
    nav.hidden = false;
    trigger.popoverTargetElement = nav;
    nav.before(trigger);
    for (const heading of headings) {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.textContent = heading.dataset.tocLabel || heading.textContent.trim();
      link.href = '#' + heading.id;
      link.className = 'toc__link ' + heading.localName;
      link.addEventListener('click', event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey) return;
        const details = heading.closest('details');
        if (details) details.open = true;
        nav.hidePopover();
        if (location.hash === link.hash) window.dispatchEvent(new Event('hashchange'));
      });
      item.append(link);
      list.append(item);
    }
  }
}
function assignMissingIds(headings) {
  const slugMap = new Map();

  headings.forEach((heading) => {
    if (heading.id) {
      return;
    }

    const base = slugify(heading.dataset.tocLabel || heading.textContent.trim());
    const count = slugMap.get(base) || 0;
    slugMap.set(base, count + 1);
    heading.id = count === 0 ? base : `${base}-${count + 1}`;
  });
}

function slugify(text) {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^\p{L}0-9\s-]/gu, '')
    .trim()
    .replace(/[\s_-]+/g, '-');
}
