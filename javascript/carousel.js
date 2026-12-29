// Home page photo carousel: CSS scroll-snap + small controller.
// Replaces bulma-carousel (no external dependencies). Behavior kept:
// one slide at a time, prev/next arrows, autoplay every 5s, loop,
// swipe on touch devices (native scrolling).
document.addEventListener('DOMContentLoaded', function () {
    var carousel = document.querySelector('#carousel-demo');
    if (!carousel) return;
    var items = carousel.querySelectorAll('.carousel-item');
    if (items.length < 2) return;

    // Wrapper to position the arrows over the carousel
    var wrap = document.createElement('div');
    wrap.className = 'carousel-wrap';
    carousel.parentNode.insertBefore(wrap, carousel);
    wrap.appendChild(carousel);

    function makeButton(direction, label) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'carousel-nav carousel-nav--' + direction;
        btn.setAttribute('aria-label', label);
        return btn;
    }
    const ru = document.documentElement.lang === 'ru';
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const pause = document.createElement('button');
    pause.type = 'button';
    pause.className = 'carousel-pause';
    wrap.prepend(pause);
    var prev = makeButton('prev', ru ? 'Предыдущий слайд' : 'Previous slide');
    var next = makeButton('next', ru ? 'Следующий слайд' : 'Next slide');
    wrap.appendChild(prev);
    wrap.appendChild(next);

    var index = 0;

    function goTo(i, smooth) {
        index = (i + items.length) % items.length;
        carousel.scrollTo({
            left: index * carousel.clientWidth,
            behavior: motion.matches || smooth === false ? 'auto' : 'smooth'
        });
    }

    prev.addEventListener('click', function () { goTo(index - 1); });
    next.addEventListener('click', function () { goTo(index + 1); });

    // Keep index in sync with manual swipes
    var scrollTimer;
    carousel.addEventListener('scroll', function () {
        clearTimeout(scrollTimer);
        scrollTimer = setTimeout(function () {
            index = Math.round(carousel.scrollLeft / carousel.clientWidth);
        }, 100);
    }, { passive: true });

    // Keep the current slide aligned when the window is resized
    window.addEventListener('resize', function () { goTo(index, false); });

    let paused = false;
    let hovering = false;
    let timer;
    function update() {
        clearInterval(timer);
        pause.hidden = motion.matches;
        pause.textContent = paused ? (ru ? 'Продолжить' : 'Play') : (ru ? 'Пауза' : 'Pause');
        if (!paused && !motion.matches && !hovering && !document.hidden) {
            timer = setInterval(() => goTo(index + 1), 5000);
        }
    }
    function stop() {
        paused = true;
        update();
    }
    pause.addEventListener('click', () => { paused = !paused; update(); });
    wrap.addEventListener('focusin', event => { if (event.target !== pause) stop(); });
    pause.addEventListener('focus', () => { if (pause.matches(':focus-visible')) stop(); });
    wrap.addEventListener('pointerenter', event => {
        if (event.pointerType === 'mouse') { hovering = true; update(); }
    });
    wrap.addEventListener('pointerleave', event => {
        if (event.pointerType === 'mouse') { hovering = false; update(); }
    });
    carousel.addEventListener('touchstart', stop, { passive: true });
    motion.addEventListener('change', update);
    document.addEventListener('visibilitychange', update);
    update();
});
