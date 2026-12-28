(() => {
  const nav = document.querySelector(".navbar");
  const button = nav.querySelector(".navbar-toggle");
  const panel = nav.querySelector(".navbar-collapse");
  const toggles = nav.querySelectorAll(".dropdown-toggle");

  function closeDropdowns() {
    for (const toggle of nav.querySelectorAll(".open > .dropdown-toggle")) {
      toggle.parentElement.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    }
  }

  function setMenu(open) {
    closeDropdowns();
    if (panel.classList.contains("in") === open) return;
    panel.classList.toggle("in", open);
    button.setAttribute("aria-expanded", String(open));
    if (open) panel.scrollTop = 0;
  }

  const path = location.pathname.replace(/\/$/, "");
  for (const link of panel.querySelectorAll(".navbar-center a.name")) {
    if (link.pathname.replace(/\/$/, "") === path) link.setAttribute("aria-current", "page");
  }

  button.addEventListener("click", () => setMenu(!panel.classList.contains("in")));
  for (const toggle of toggles) {
    toggle.addEventListener("click", event => {
      event.preventDefault();
      const open = toggle.parentElement.classList.contains("open");
      closeDropdowns();
      if (!open) {
        toggle.parentElement.classList.add("open");
        toggle.setAttribute("aria-expanded", "true");
      }
    });
    toggle.addEventListener("keydown", event => {
      if (event.key === " ") {
        event.preventDefault();
        toggle.click();
      }
    });
  }

  document.addEventListener("click", event => {
    if (!nav.contains(event.target) || event.target.closest("a.name")) setMenu(false);
    else if (!event.target.closest(".dropdown")) closeDropdowns();
  });
  document.addEventListener("focusin", event => {
    if (!nav.contains(event.target)) setMenu(false);
  });
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    const active = nav.querySelector(".open > .dropdown-toggle");
    if (active) {
      closeDropdowns();
      active.focus();
    } else if (panel.classList.contains("in")) {
      setMenu(false);
      button.focus();
    }
  });
  window.matchMedia("(max-width: 1152px)").addEventListener("change", () => setMenu(false));
})();
