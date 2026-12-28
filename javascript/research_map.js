// The map and the list share the filter stored in the URL.

const mapRoot = document.querySelector('[data-research-map]');

if (mapRoot) {
  const nodes = [...mapRoot.querySelectorAll('.research-map__nodes .research-map__node')]; // not the legend
  const edges = [...mapRoot.querySelectorAll('.research-map__edge')];
  const hubs = [...mapRoot.querySelectorAll('.research-map__hub')];
  const labels = [...mapRoot.querySelectorAll('.research-map__label')];
  const chips = [...mapRoot.querySelectorAll('.research-map__chip')];
  const directionButtons = [...mapRoot.querySelectorAll('[data-direction]')];
  const rows = [...mapRoot.querySelectorAll('.research-map__work')];
  const openBlocks = [...mapRoot.querySelectorAll('[data-open-topic]')];
  const abstracts = [...mapRoot.querySelectorAll('[data-abstract]')];
  const panelTitle = mapRoot.querySelector('[data-panel-title]');
  const panelCount = mapRoot.querySelector('[data-panel-count]');
  const defaultTitle = panelTitle.textContent;
  const ru = document.documentElement.lang === 'ru';
  const compact = matchMedia('(max-width: 768px)');
  const figure = mapRoot.querySelector('figure');
  const controls = document.createElement('div');
  controls.className = 'research-map__controls';
  const picker = document.createElement('select');
  picker.setAttribute('aria-label', ru ? 'Темы и руководители' : 'Topics and advisors');
  const showMap = document.createElement('button');
  showMap.textContent = ru ? 'Карта' : 'Map';
  function toggleMap(open) {
    figure.hidden = !open;
    showMap.setAttribute('aria-expanded', String(open));
  }
  showMap.addEventListener('click', () => toggleMap(figure.hidden));
  compact.addEventListener('change', () => toggleMap(!compact.matches));
  toggleMap(!compact.matches);
  const count = document.createElement('output');
  controls.append(picker,showMap,count);
  figure.before(controls);
  const options = new Map();
  picker.add(new Option(chips.find(c => 'reset' in c.dataset).textContent.trim(), ''));
  function add(kind,id,title,topics) {
    const key = kind + ':' + id;
    options.set(key, {key,kind,id,title,topics});
    if (kind !== 'work') picker.add(new Option(title,key));
  }
  directionButtons.forEach(d => add('direction',d.dataset.direction,d.firstChild.textContent.trim(),d.dataset.directionTopics.split(' ')));
  chips.filter(c => c.dataset.topic).forEach(c => add('topic',c.dataset.topic,c.firstChild.textContent.trim()));
  hubs.forEach(h => add('advisor',h.dataset.advisor,h.dataset.name));
  rows.forEach(r => add('work',r.dataset.id,r.querySelector('button').textContent.trim()));

  let selection;
  function matches(el) {
    if (!selection) return true;
    const {kind,id,topics,advisor} = selection;
    if (kind === 'work') return el.dataset.id === id;
    const authors = el.dataset.advisors.split(' ');
    if (kind === 'advisor') return authors.includes(id);
    const tags = el.dataset.topics.split(' ');
    if (kind === 'direction') return tags.some(tag => topics.includes(tag));
    return tags.includes(id) && (!advisor || authors.includes(advisor));
  }

  const render = () => {
    mapRoot.classList.toggle('is-selected', Boolean(selection));
    const active = new Set(nodes.filter((n) => selection && matches(n)).map((n) => n.dataset.id));
    nodes.forEach((n) => n.classList.toggle('is-active', active.has(n.dataset.id)));

    const activeHubs = new Set();
    const advisor = selection?.advisor || (selection?.kind === 'advisor' && selection.id);
    edges.forEach((e) => {
      const on = active.has(e.dataset.work) && (!advisor || e.dataset.advisor === advisor);
      e.classList.toggle('is-active', on);
      if (on) activeHubs.add(e.dataset.advisor);
    });
    hubs.forEach((h) => {
      const on = activeHubs.has(h.dataset.advisor);
      h.classList.toggle('is-active', on);
      h.setAttribute('aria-pressed', String(h.dataset.advisor === advisor));
    });
    const activeTopics = selection?.kind === 'topic' ? [selection.id] : selection?.topics || [];
    labels.forEach((l) => l.classList.toggle('is-active', activeTopics.includes(l.dataset.topic)));
    directionButtons.forEach((d) => d.setAttribute('aria-pressed', String(selection?.kind === 'direction' && d.dataset.direction === selection.id)));
    chips.forEach((c) => {
      const pressed = selection ? selection.kind === 'topic' && c.dataset.topic === selection.id : 'reset' in c.dataset;
      c.setAttribute('aria-pressed', String(pressed));
    });
    openBlocks.forEach((b) => { b.hidden = !(selection?.kind === 'topic' && b.dataset.openTopic === selection.id); });

    let shown = 0;
    rows.forEach((r) => {
      r.hidden = !matches(r);
      if (!r.hidden) shown += 1;
    });
    abstracts.forEach(el => { el.hidden = selection?.kind !== 'work'; });
    panelTitle.textContent = selection?.title || defaultTitle;
    panelCount.textContent = shown;
    count.textContent = defaultTitle + ' · ' + shown;
    if (picker.lastElementChild.dataset.temporary) picker.lastElementChild.remove();
    picker.value = selection?.key || '';
    if (picker.selectedIndex < 0) {
      picker.add(new Option(selection.title,selection.key));
      picker.lastElementChild.dataset.temporary = 'true';
      picker.value = selection.key;
    }
  };

  function restore() {
    selection = options.get(new URL(location.href).searchParams.get('filter'));
    render();
  }
  function select(key, jump = false) {
    const url = new URL(location.href);
    if (!key || key === selection?.key) url.searchParams.delete('filter');
    else url.searchParams.set('filter',key);
    history.pushState(null,'',url);
    restore();
    if (jump) {
      const title = panelTitle.parentElement;
      title.tabIndex = -1;
      title.focus({preventScroll:true});
      title.scrollIntoView();
    }
  }
  window.addEventListener('popstate',restore);
  picker.addEventListener('change', () => select(picker.value));
  chips.forEach(c => c.addEventListener('click', () => select(c.dataset.topic ? 'topic:'+c.dataset.topic : '')));
  directionButtons.forEach(d => d.addEventListener('click', () => select('direction:'+d.dataset.direction)));
  hubs.forEach(h => {
    const choose = () => select('advisor:'+h.dataset.advisor);
    h.addEventListener('click',choose);
    h.addEventListener('keydown',event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        choose();
      }
    });
  });
  rows.forEach(row => row.querySelector('button').addEventListener('click', () => select('work:'+row.dataset.id,true)));
  nodes.forEach(node => node.addEventListener('click', () => select('work:'+node.dataset.id,true)));
  document.addEventListener('keydown',event => {
    if (event.key === 'Escape' && selection && !document.querySelector(':popover-open')) select('');
  });

  const matrix = mapRoot.querySelector('.research-map__matrix');
  const ranked = document.createElement('details');
  const rankTitle = document.createElement('summary');
  rankTitle.textContent = mapRoot.querySelector('.research-map__panel + h2').textContent;
  ranked.append(rankTitle);
  ranked.className = 'research-map__ranked';
  controls.after(ranked);
  mapRoot.classList.add('has-controls');
  for (const row of matrix.tBodies[0].rows) {
    const advisor = row.dataset.advisor;
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = row.cells[0].textContent.trim();
    details.append(summary);
    const links = [];
    for (const cell of row.querySelectorAll('td')) {
      const n = Number(cell.textContent);
      if (!n) continue;
      const topic = labels[cell.cellIndex-1];
      const id = topic.dataset.topic;
      const key = 'pair:'+advisor+':'+id;
      const title = options.get('advisor:'+advisor).title+' · '+topic.textContent;
      options.set(key,{kind:'topic',key,id,advisor,title});
      const button = document.createElement('button');
      button.textContent = n;
      button.setAttribute('aria-label',title+' · '+n);
      button.addEventListener('click', () => select(key,true));
      cell.replaceChildren(button);
      const link = document.createElement('button');
      link.textContent = topic.textContent+' · '+n;
      link.addEventListener('click', () => select(key,true));
      links.push({link,n});
    }
    details.append(...links.sort((a,b) => b.n-a.n).map(item => item.link));
    ranked.append(details);
  }
  restore();

  // Zoom and pan through the SVG viewBox. Labels, hubs and strokes keep their screen size and
  // points grow only with sqrt(zoom), so zooming in pulls crowded clusters apart.
  // The page keeps scrolling with a plain wheel or a one-finger swipe: zoom with Ctrl/Cmd + wheel
  // (a trackpad pinch arrives as Ctrl + wheel), the buttons, or a pinch once the map is zoomed in.
  const svg = mapRoot.querySelector('.research-map__svg');
  const hint = mapRoot.querySelector('[data-zoom-hint]');
  const [, , width, height] = svg.getAttribute('viewBox').split(' ').map(Number);
  const MAX_ZOOM = 8;
  const baseRadius = new Map(nodes.map((n) => [n, Number(n.getAttribute('r'))]));
  let view = { x: 0, y: 0, w: width, h: height };

  const zoomLevel = () => width / view.w;

  const hubLabels = hubs.map(h => h.querySelector('text'));
  function fitLabels() {
    if (figure.hidden) return;
    const frame = svg.getBoundingClientRect();
    const seen = [];
    const elements = [...labels,...hubLabels];
    const boxes = elements.map(el => el.getBoundingClientRect());
    elements.forEach((el,i) => {
      const box = boxes[i];
      const hide = box.left < frame.left || box.right > frame.right ||
        box.top < frame.top || box.bottom > frame.bottom ||
        (zoomLevel() < 1.5 && hubLabels.includes(el)) ||
        seen.some(b => box.left < b.right+4 && box.right > b.left-4 && box.top < b.bottom+4 && box.bottom > b.top-4);
      el.style.visibility = hide ? 'hidden' : '';
      if (!hide) seen.push(box);
    });
  }
  let frame;
  const applyView = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(fitLabels);
    const k = zoomLevel();
    svg.setAttribute('viewBox', `${view.x} ${view.y} ${view.w} ${view.h}`);
    // Text and hubs are divided by zoom x on-screen scale of the SVG, so they stay ~13px on any
    // screen; the scale is floored at 0.5 so labels do not swamp the map on a phone at 1x.
    mapRoot.style.setProperty('--rm-zoom', k * Math.max(svg.clientWidth / width, 0.5));
    mapRoot.classList.toggle('is-zoomed', k > 1.001);
    nodes.forEach((n) => n.setAttribute('r', (baseRadius.get(n) / Math.sqrt(k)).toFixed(2)));
  };

  // Zoom by `factor` keeping the user-space point (cx, cy) under the same screen position.
  const zoomAt = (factor, cx = view.x + view.w / 2, cy = view.y + view.h / 2) => {
    const k = Math.min(MAX_ZOOM, Math.max(1, zoomLevel() * factor));
    const w = width / k;
    const h = height / k;
    view = {
      x: Math.min(width - w, Math.max(0, cx - ((cx - view.x) * w) / view.w)),
      y: Math.min(height - h, Math.max(0, cy - ((cy - view.y) * h) / view.h)),
      w,
      h,
    };
    applyView();
  };

  const toUser = (clientX, clientY) => {
    const box = svg.getBoundingClientRect();
    return {
      x: view.x + ((clientX - box.left) / box.width) * view.w,
      y: view.y + ((clientY - box.top) / box.height) * view.h,
    };
  };

  mapRoot.querySelectorAll('[data-zoom]').forEach((button) => button.addEventListener('click', () => {
    if (button.dataset.zoom === 'reset') {
      view = { x: 0, y: 0, w: width, h: height };
      applyView();
    } else {
      zoomAt(button.dataset.zoom === 'in' ? 1.6 : 1 / 1.6);
    }
  }));

  new ResizeObserver(applyView).observe(svg);
  document.fonts.ready.then(fitLabels);
  applyView();

  let hintTimer = null;
  svg.addEventListener('wheel', (event) => {
    if (!event.ctrlKey && !event.metaKey) {
      hint.classList.add('is-visible');
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => hint.classList.remove('is-visible'), 1200);
      return;
    }
    event.preventDefault();
    const p = toUser(event.clientX, event.clientY);
    // A trackpad pinch sends small deltas, a mouse wheel notch ~100: cap one step at ~1.65x.
    zoomAt(Math.exp(-Math.max(-50, Math.min(50, event.deltaY)) * 0.01), p.x, p.y);
  }, { passive: false });

  // Drag to pan (mouse: any zoom level above 1; touch: only when zoomed, see touch-action in CSS).
  // A drag longer than a few pixels swallows the click that follows, so it does not select a point.
  const pointers = new Map();
  let drag = null;
  let pinch = null;
  let suppressClick = false;

  svg.addEventListener('pointerdown', (event) => {
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    suppressClick = false; // a flag left by a gesture that produced no click must not eat this one
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y), zoom: zoomLevel() };
      drag = null; // a drag that turns into a pinch ends here
      suppressClick = true;
      mapRoot.classList.remove('is-dragging');
    } else if (zoomLevel() > 1.001) {
      drag = { x: event.clientX, y: event.clientY, view: { ...view }, moved: false, id: event.pointerId };
    }
  });

  svg.addEventListener('pointermove', (event) => {
    if (!pointers.has(event.pointerId)) return;
    if (event.pointerType === 'mouse' && event.buttons === 0) {
      endPointer(event); // the button was released outside the window before the drag started
      return;
    }
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pinch && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const p = toUser((a.x + b.x) / 2, (a.y + b.y) / 2);
      zoomAt((pinch.zoom * Math.hypot(a.x - b.x, a.y - b.y)) / pinch.dist / zoomLevel(), p.x, p.y);
      return;
    }
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    if (!drag.moved) {
      drag.moved = true;
      svg.setPointerCapture(drag.id); // only now, so that a plain click still reaches its target
      mapRoot.classList.add('is-dragging');
    }
    const box = svg.getBoundingClientRect();
    view.x = Math.min(width - view.w, Math.max(0, drag.view.x - (dx / box.width) * view.w));
    view.y = Math.min(height - view.h, Math.max(0, drag.view.y - (dy / box.height) * view.h));
    applyView();
  });

  function endPointer(event) {
    pointers.delete(event.pointerId);
    if (pointers.size < 2) pinch = null;
    if (drag && drag.id === event.pointerId) {
      suppressClick = drag.moved;
      drag = null;
      mapRoot.classList.remove('is-dragging');
    }
  }
  // On window: before pointer capture starts, a release outside the SVG would not reach it.
  window.addEventListener('pointerup', endPointer);
  window.addEventListener('pointercancel', endPointer);

  svg.addEventListener('click', (event) => {
    if (suppressClick) {
      event.stopPropagation();
      suppressClick = false;
    }
  }, true);
}
