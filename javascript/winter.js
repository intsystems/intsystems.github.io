(() => {
  const canvas = document.querySelector(".hero__snow");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let width, height, flakes = [];
  new ResizeObserver(([entry]) => {
    ({width, height} = entry.contentRect);
    const scale = Math.min(window.devicePixelRatio, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.scale(scale, scale);
    ctx.fillStyle = ctx.strokeStyle = "#f3fbff";
    const count = Math.min(90, Math.round(width * height / 12000));
    flakes = Array.from({length: count}, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      speed: 12 + Math.random() * 24,
      radius: 1 + Math.random() * 1.6,
      star: Math.random() < .2,
    }));
  }).observe(canvas);

  let frame, last, visible;
  function draw(time) {
    const dt = Math.min((time - last) / 1000, .1);
    last = time;
    ctx.clearRect(0, 0, width, height);
    for (const flake of flakes) {
      flake.y += flake.speed * dt;
      if (flake.y > height + 6) flake.y = -6;
      const x = flake.x + 14 * Math.sin(time / 3000 + flake.x);
      ctx.globalAlpha = .25 + flake.radius * .15;
      ctx.beginPath();
      if (flake.star) {
        for (let i = 0; i < 6; i++) {
          const angle = time / 4000 + flake.x + i * Math.PI / 3;
          ctx.moveTo(x, flake.y);
          ctx.lineTo(x + 5 * Math.cos(angle), flake.y + 5 * Math.sin(angle));
        }
        ctx.stroke();
      } else {
        ctx.arc(x, flake.y, flake.radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    frame = requestAnimationFrame(draw);
  }

  function update() {
    cancelAnimationFrame(frame);
    if (visible && !document.hidden) {
      last = performance.now();
      frame = requestAnimationFrame(draw);
    }
  }
  document.addEventListener("visibilitychange", update);
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    update();
  }).observe(canvas);
})();
