// Animation of the evaluation's concept vector swap for one comparison.
// A is a straightaway match and B a left-turn match for the same test scene. Each concept vector
// representation is drawn in three dimensions like the figure above: a direction (x, y, z) and a
// length, near one for a present concept and near zero for an absent one. A's Straight and B's Left
// use the Straightaway and Gentle left directions from that figure.
// The mixed set starts empty and is filled from A, then each group switches to B. Straight and Left
// switch together as one group, as in the paper, and Right switches alone.
// The shares follow CCW-Net's straightaway row in Table 2 of the paper (active Straight 98.1%,
// inactive concepts 1.9%).
// shift is how far each group's switch moves the steering output (-1 full left, 1 full right).
const SW_CONCEPTS = ["Straight", "Left", "Right"];
const SW_A = {
  label: "straightaway", view: { road: "M48,100 L48,-10", curbs: false, steer: 0 },
  vectors: [{ dir: [-0.08, 0.57, 0.82], len: 0.92 }, { dir: [-0.67, -0.63, -0.40], len: 0.14 }, { dir: [-0.58, -0.04, 0.81], len: 0.14 }]
};
const SW_B = {
  label: "left turn", view: { road: "M48,100 L48,62 C48,40 40,20 18,-10", curbs: true, steer: -0.35 },
  vectors: [{ dir: [0.79, 0.30, -0.54], len: 0.14 }, { dir: [-0.67, -0.57, 0.47], len: 0.92 }, { dir: [0.38, 0.58, 0.72], len: 0.14 }]
};
const SW_START_OUTPUT = 0;
const SW_FILL_SAY = "Fill it with every concept vector representation from the A match, and the model drives straight.";
const SW_GROUPS = [
  { name: "Right", slots: [2], active: false, shift: -0.012,
    say: "Switching Right from A to B minimally moves the output." },
  { name: "Straight to Left", slots: [0, 1], active: true, shift: -0.588,
    say: "Switching Straight and Left from A to B turns the output from straight to left." }
];

(() => {
  const root = document.getElementById("swap-fig");
  const status = document.getElementById("swap-status");
  const toggle = document.getElementById("swap-toggle");
  if (!(root && status && toggle && typeof crSceneSVG === "function")) return;

  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const COL_X = [170, 265, 360];
  const ROW_Y = { a: 70, h: 205, b: 340 };
  const R = 38;
  const GAUGE_LEFT = 590, GAUGE_CENTER = 680, GAUGE_RIGHT = 770, GAUGE_Y = 205;
  const BAR_X = 670, BAR_MAX = 85;
  const total = SW_GROUPS.reduce((s, g) => s + Math.abs(g.shift), 0);
  const gaugeX = (out) => GAUGE_CENTER + out * (GAUGE_RIGHT - GAUGE_CENTER);
  const share = (g) => Math.round((100 * Math.abs(g.shift)) / total);
  const vec = (v) => { const n = Math.hypot(v.dir[0], v.dir[1], v.dir[2]) || 1; return v.dir.map((x) => (x / n) * v.len); };
  const A = SW_A.vectors.map(vec), B = SW_B.vectors.map(vec);
  let yaw = -0.6;
  const pitch = 0.35;
  const project = (p) => {
    const x1 = p[0] * Math.cos(yaw) - p[1] * Math.sin(yaw);
    const y1 = p[0] * Math.sin(yaw) + p[1] * Math.cos(yaw);
    return [R * x1, -R * (y1 * Math.sin(pitch) + p[2] * Math.cos(pitch))];
  };

  const text = (x, y, s, cls, anchor) =>
    '<text x="' + x + '" y="' + y + '" class="' + cls + '" text-anchor="' + (anchor || "middle") + '">' + s + "</text>";
  const plotMarkup = (row, j) => '<g class="sw-plot" data-row="' + row + '" data-slot="' + j + '" transform="translate(' + COL_X[j] + "," + ROW_Y[row] + ')">' +
    '<circle class="sw-ring" r="' + R + '"></circle><path class="sw-eq"></path>' +
    '<line class="sw-axis"></line><line class="sw-axis"></line><line class="sw-axis"></line>' +
    '<line class="sw-drop"></line><line class="sw-drop"></line>' +
    '<line class="sw-vec"></line><polygon class="sw-vhead"></polygon><circle class="sw-origin" r="2"></circle></g>';
  const arrow = (x1, x2, y) => '<line class="sw-line" x1="' + x1 + '" y1="' + y + '" x2="' + (x2 - 6) + '" y2="' + y + '"></line>' +
    '<polygon class="sw-linehead" points="' + x2 + "," + y + " " + (x2 - 8) + "," + (y - 5) + " " + (x2 - 8) + "," + (y + 5) + '"></polygon>';

  let m = '<svg viewBox="0 0 800 412" role="img" aria-label="Animation of the concept vector swap in three dimensions. The concept vector representations of a straightaway match, A, are switched one group at a time to those of a left-turn match, B. Switching Right minimally moves the steering output, and switching Straight and Left together turns it from straight to left.">';
  SW_CONCEPTS.forEach((c, j) => { m += text(COL_X[j], 20, c, "sw-name"); });
  m += crSceneSVG(SW_A.view, 'x="20" y="34" width="72" height="72"');
  m += text(56, 122, "A match", "sw-name") + text(56, 136, SW_A.label, "sw-sub");
  m += crSceneSVG(SW_B.view, 'x="20" y="304" width="72" height="72"');
  m += text(56, 392, "B match", "sw-name") + text(56, 406, SW_B.label, "sw-sub");
  m += text(56, 201, "Mixed", "sw-name") + text(56, 215, "fed to the model", "sw-sub");
  const pair = SW_GROUPS.find((g) => g.slots.length > 1);
  if (pair) {
    const x0 = COL_X[Math.min(...pair.slots)] - R - 9, x1 = COL_X[Math.max(...pair.slots)] + R + 9;
    m += '<rect class="sw-pair" x="' + x0 + '" y="' + (ROW_Y.h - R - 8) + '" width="' + (x1 - x0) + '" height="' + (2 * R + 16) + '" rx="10"></rect>' +
      text((x0 + x1) / 2, ROW_Y.h + R + 25, "switch together", "sw-sub");
  }
  ["a", "b", "h"].forEach((row) => SW_CONCEPTS.forEach((c, j) => { m += plotMarkup(row, j); }));
  m += arrow(412, 444, GAUGE_Y) + '<rect class="sw-model" x="448" y="183" width="72" height="44" rx="6"></rect>' + text(484, 210, "Model", "sw-name");
  m += arrow(524, 576, GAUGE_Y);
  m += text(GAUGE_CENTER, 172, "Steering output", "sw-name");
  m += '<line class="sw-track" x1="' + GAUGE_LEFT + '" y1="' + GAUGE_Y + '" x2="' + GAUGE_RIGHT + '" y2="' + GAUGE_Y + '"></line>';
  [[GAUGE_LEFT, "left"], [GAUGE_CENTER, "straight"], [GAUGE_RIGHT, "right"]].forEach(([x, s]) => {
    m += '<line class="sw-tick" x1="' + x + '" y1="' + (GAUGE_Y - 6) + '" x2="' + x + '" y2="' + (GAUGE_Y + 6) + '"></line>' + text(x, GAUGE_Y + 22, s, "sw-sub");
  });
  m += '<circle class="sw-needle" cx="' + gaugeX(SW_START_OUTPUT) + '" cy="' + GAUGE_Y + '" r="7"></circle>';
  m += text(GAUGE_CENTER, 290, "Output movement per switch", "sw-name");
  SW_GROUPS.forEach((g, k) => {
    const y = 316 + 26 * k;
    m += text(570, y + 4, g.name, "sw-sub", "start") +
      '<rect class="sw-bar' + (g.active ? " on" : "") + '" data-group="' + k + '" x="' + BAR_X + '" y="' + (y - 7) + '" width="0" height="12"></rect>' +
      '<text class="sw-pct" data-group="' + k + '" x="' + BAR_X + '" y="' + (y + 4) + '"></text>';
  });
  m += "</svg>";
  root.innerHTML = m;

  const svg = root.querySelector("svg");
  const needle = svg.querySelector(".sw-needle");
  const bars = SW_GROUPS.map((g, k) => svg.querySelector('.sw-bar[data-group="' + k + '"]'));
  const pcts = SW_GROUPS.map((g, k) => svg.querySelector('.sw-pct[data-group="' + k + '"]'));
  const set = (el, attrs) => { Object.keys(attrs).forEach((k) => el.setAttribute(k, attrs[k])); };
  const plotAt = (row, j) => svg.querySelector('.sw-plot[data-row="' + row + '"][data-slot="' + j + '"]');
  const plots = {};
  ["a", "b", "h"].forEach((row) => {
    plots[row] = SW_CONCEPTS.map((c, j) => {
      const g = plotAt(row, j);
      return {
        g, ring: g.querySelector(".sw-ring"), eq: g.querySelector(".sw-eq"), axes: g.querySelectorAll(".sw-axis"),
        drops: g.querySelectorAll(".sw-drop"), vec: g.querySelector(".sw-vec"), head: g.querySelector(".sw-vhead"),
        v: row === "b" ? B[j] : A[j], from: row === "b" ? "b" : "a"
      };
    });
  });

  const drawPlot = (pl) => {
    const v = pl.v;
    const eq = [];
    for (let k = 0; k <= 40; k++) {
      const t = (k / 40) * 2 * Math.PI;
      const p = project([Math.cos(t), Math.sin(t), 0]);
      eq.push((k ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1));
    }
    pl.eq.setAttribute("d", eq.join(" "));
    [[1.05, 0, 0], [0, 1.05, 0], [0, 0, 1.05]].forEach((e, a) => {
      const p = project(e);
      set(pl.axes[a], { x1: 0, y1: 0, x2: p[0], y2: p[1] });
    });
    const empty = pl.from === null;
    [pl.vec, pl.head].forEach((el) => { el.style.display = empty ? "none" : ""; });
    const tip = project(v), foot = project([v[0], v[1], 0]);
    const long = !empty && Math.hypot(v[0], v[1], v[2]) > 0.3;
    set(pl.drops[0], { x1: 0, y1: 0, x2: foot[0], y2: foot[1] });
    set(pl.drops[1], { x1: foot[0], y1: foot[1], x2: tip[0], y2: tip[1] });
    pl.drops.forEach((d) => { d.style.display = long ? "" : "none"; });
    const len2 = Math.hypot(tip[0], tip[1]) || 1;
    const ux = tip[0] / len2, uy = tip[1] / len2;
    const hl = Math.min(long ? 9 : 5, Math.max(3, 0.6 * len2)), hw = hl * 0.55;
    const bx = tip[0] - ux * hl, by = tip[1] - uy * hl;
    set(pl.vec, { x1: 0, y1: 0, x2: bx, y2: by, class: "sw-vec from-" + pl.from + (long ? "" : " short") });
    set(pl.head, {
      points: tip[0] + "," + tip[1] + " " + (bx - uy * hw) + "," + (by + ux * hw) + " " + (bx + uy * hw) + "," + (by - ux * hw),
      class: "sw-vhead from-" + pl.from
    });
  };
  const drawAll = () => ["a", "b", "h"].forEach((row) => plots[row].forEach(drawPlot));
  const setMixed = (j, from) => { const pl = plots.h[j]; pl.v = from === null ? [0, 0, 0] : from === "b" ? B[j] : A[j]; pl.from = from; drawPlot(pl); };
  const light = (row, slots, on) => slots.forEach((j) => { plots.h[j].ring.classList.toggle("lit", on); plots[row][j].ring.classList.toggle("lit", on); });
  const say = (s) => { status.textContent = s; };
  const finalText = () => "Share of the movement: " + SW_GROUPS.map((g) => g.name + " " + share(g) + "%").join(", ") +
    ". The evaluation repeats this in both orders and averages the results.";
  const showShares = () => SW_GROUPS.forEach((g, k) => {
    const w = (BAR_MAX * Math.abs(g.shift)) / total;
    bars[k].setAttribute("width", w);
    pcts[k].setAttribute("x", BAR_X + w + 5);
    pcts[k].textContent = share(g) + "%";
  });

  let dragX = null;
  svg.addEventListener("pointerdown", (e) => { dragX = e.clientX; svg.setPointerCapture(e.pointerId); });
  svg.addEventListener("pointermove", (e) => {
    if (dragX === null) return;
    yaw += (e.clientX - dragX) * 0.01;
    dragX = e.clientX;
    drawAll();
  });
  const endDrag = () => { dragX = null; };
  svg.addEventListener("pointerup", endDrag);
  svg.addEventListener("pointercancel", endDrag);
  drawAll();

  if (reduce) {
    SW_CONCEPTS.forEach((c, j) => setMixed(j, "b"));
    needle.setAttribute("cx", gaugeX(SW_START_OUTPUT + SW_GROUPS.reduce((s, g) => s + g.shift, 0)));
    showShares();
    say(finalText());
    toggle.hidden = true;
    return;
  }

  let userPaused = false, visible = false;
  const gate = () => new Promise((resolve) => {
    const check = () => (userPaused || !visible ? setTimeout(check, 150) : resolve());
    check();
  });
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const tween = (ms, fn) => new Promise((resolve) => {
    const t0 = performance.now();
    const step = (now) => {
      const k = Math.min(1, (now - t0) / ms);
      fn(k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2);
      if (k < 1) requestAnimationFrame(step); else resolve();
    };
    requestAnimationFrame(step);
  });
  const slideIn = (row) => (j) => {
    const ghost = plots[row][j].g.cloneNode(true);
    ghost.removeAttribute("data-row");
    ghost.classList.add("ghost");
    svg.appendChild(ghost);
    return tween(800, (e) => {
      ghost.setAttribute("transform", "translate(" + COL_X[j] + "," + (ROW_Y[row] + (ROW_Y.h - ROW_Y[row]) * e) + ")");
    }).then(() => ghost.remove());
  };

  const play = async () => {
    for (let round = 0; ; round++) {
      SW_CONCEPTS.forEach((c, j) => setMixed(j, null));
      needle.setAttribute("cx", gaugeX(SW_START_OUTPUT));
      needle.setAttribute("opacity", 0);
      bars.forEach((b) => b.setAttribute("width", 0));
      pcts.forEach((p) => { p.textContent = ""; });
      say("The mixed set starts empty.");
      await gate();
      await wait(1400);
      const all = SW_CONCEPTS.map((c, j) => j);
      say(SW_FILL_SAY);
      light("a", all, true);
      await Promise.all(all.map(slideIn("a")));
      all.forEach((j) => setMixed(j, "a"));
      await tween(500, (e) => { needle.setAttribute("opacity", e); });
      await wait(1400);
      light("a", all, false);
      let out = SW_START_OUTPUT;
      const order = round % 2 === 0 ? [0, 1] : [1, 0];
      for (const k of order) {
        await gate();
        const g = SW_GROUPS[k];
        say(g.say);
        light("b", g.slots, true);
        await Promise.all(g.slots.map(slideIn("b")));
        g.slots.forEach((j) => setMixed(j, "b"));
        const from = out, to = out + g.shift;
        const w = (BAR_MAX * Math.abs(g.shift)) / total;
        await tween(800, (e) => {
          needle.setAttribute("cx", gaugeX(from + (to - from) * e));
          bars[k].setAttribute("width", w * e);
        });
        out = to;
        await wait(1200);
        light("b", g.slots, false);
      }
      showShares();
      say(finalText());
      await wait(4000);
    }
  };

  toggle.addEventListener("click", () => {
    userPaused = !userPaused;
    toggle.textContent = userPaused ? "Play" : "Pause";
  });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.3 }).observe(root);
  } else {
    visible = true;
  }
  play();
})();
