(() => {
  function init() {
    if (!matchMedia("(min-width: 1153px) and (prefers-reduced-motion: no-preference)").matches) return;
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("visible");
        observer.unobserve(entry.target);
      }
    });

    for (const el of document.querySelectorAll(".fade-in-section, .fade-in-left, .fade-in-right")) {
      if (el.getBoundingClientRect().top >= window.innerHeight) observer.observe(el);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
