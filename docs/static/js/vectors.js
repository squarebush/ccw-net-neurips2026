// Illustration of concept vectors with CarRacing's concepts. The directions are made up for the picture.
// Each concept has its own vector. A present concept gets a direction (x, y, z), drawn at length 0.92,
// so the arrowhead touches the unit sphere. An absent concept is null in a scene. Training pushes an
// absent concept's length toward zero, not exactly to it, so it is drawn as a short grey arrow of
// length 0.14 along that concept's CV_ABSENT_DIRECTIONS entry. All directions lie mostly across the
// line of sight at the starting view, so they read at full length until the plot is rotated.
const CV_CONCEPTS = ["Straight", "Left", "Right"];
// Each scene's button shows a picture drawn in the style of CarRacing's top-down view: the road's centre
// line as an SVG path in a 96 x 84 playfield (the car sits at the bottom middle, facing up), whether the
// road has red-and-white curbs, and the steering shown in the black status bar (-1 full left, 1 full right).
const CV_SCENES = [
  { name: "Straightaway", view: { road: "M48,100 L48,-10", curbs: false, steer: 0 },
    vectors: { "Straight": [-0.08, 0.57, 0.82], "Left": null, "Right": null } },
  { name: "Gentle left", view: { road: "M48,100 L48,62 C48,40 40,20 18,-10", curbs: true, steer: -0.35 },
    vectors: { "Straight": null, "Left": [-0.67, -0.57, 0.47], "Right": null } },
  { name: "Sharp left", view: { road: "M48,100 L48,44 Q48,28 32,28 L-10,28", curbs: true, steer: -1 },
    vectors: { "Straight": null, "Left": [-0.30, -0.29, -0.91], "Right": null } },
  { name: "Gentle right", view: { road: "M48,100 L48,62 C48,40 56,20 78,-10", curbs: true, steer: 0.35 },
    vectors: { "Straight": null, "Left": null, "Right": [0.55, 0.80, 0.23] } },
  { name: "Sharp right", view: { road: "M48,100 L48,44 Q48,28 64,28 L106,28", curbs: true, steer: 1 },
    vectors: { "Straight": null, "Left": null, "Right": [-0.41, -0.14, 0.90] } }
];
const CV_PRESENT_LENGTH = 0.92;
const CV_ABSENT_LENGTH = 0.14;
const CV_ABSENT_DIRECTIONS = { "Straight": [0.79, 0.30, -0.54], "Left": [-0.67, -0.63, -0.40], "Right": [-0.58, -0.04, 0.81] };

// Draws a scene in the style of CarRacing's top-down view (also used by swap.js).
// attrs adds attributes to the <svg> tag, such as a position and size inside another figure.
function crSceneSVG(v, attrs) {
  const path = (stroke, extra) => '<path d="' + v.road + '" fill="none" stroke="' + stroke + '" ' + extra + "></path>";
  const curbs = v.curbs ? path("#ffffff", 'stroke-width="25"') + path("#e00000", 'stroke-width="25" stroke-dasharray="3 3"') : "";
  const w = Math.round(Math.abs(v.steer) * 14);
  const sx = v.steer < 0 ? 48 - w : 48;
  return '<svg viewBox="0 0 96 96" aria-hidden="true"' + (attrs ? " " + attrs : "") + ">" +
    '<g clip-path="url(#cr-clip)">' +
    '<rect width="96" height="84" fill="url(#cr-grass)"></rect>' + curbs +
    path("#666666", 'stroke-width="21" stroke-linejoin="round"') +
    '<rect x="43.5" y="58" width="2" height="3" fill="#000000"></rect><rect x="50.5" y="58" width="2" height="3" fill="#000000"></rect>' +
    '<rect x="43.5" y="64" width="2" height="3" fill="#000000"></rect><rect x="50.5" y="64" width="2" height="3" fill="#000000"></rect>' +
    '<rect x="45" y="57" width="6" height="11" rx="1.5" fill="#cc0000"></rect>' +
    "</g>" +
    '<rect y="84" width="96" height="12" fill="#000000"></rect>' +
    '<rect x="4" y="87" width="2" height="7" fill="#ffffff"></rect>' +
    '<rect x="' + sx + '" y="89" width="' + w + '" height="3" fill="#00c000"></rect>' +
    "</svg>";
}

{
  const grid = document.getElementById("cv-grid");
  const tabsEl = document.getElementById("cv-scenes");
  if (grid && tabsEl) {
    const NS = "http://www.w3.org/2000/svg";
    const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let yaw = -0.6;
    const pitch = 0.35;
    let scene = 0;
    let current = null;
    let anim = null;

    const target = (s) => CV_CONCEPTS.map((c) => {
      const given = CV_SCENES[s].vectors[c];
      const d = given || CV_ABSENT_DIRECTIONS[c];
      const len = given ? CV_PRESENT_LENGTH : CV_ABSENT_LENGTH;
      const n = Math.hypot(d[0], d[1], d[2]) || 1;
      return d.map((v) => (v / n) * len);
    });

    const project = (p) => {
      const x1 = p[0] * Math.cos(yaw) - p[1] * Math.sin(yaw);
      const y1 = p[0] * Math.sin(yaw) + p[1] * Math.cos(yaw);
      const z2 = y1 * Math.sin(pitch) + p[2] * Math.cos(pitch);
      return [90 + 62 * x1, 92 - 62 * z2];
    };

    const set = (el, attrs) => { Object.keys(attrs).forEach((k) => el.setAttribute(k, attrs[k])); };

    const plots = CV_CONCEPTS.map((name) => {
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", "0 0 180 200");
      svg.setAttribute("role", "img");
      const mk = (tag, cls) => {
        const e = document.createElementNS(NS, tag);
        if (cls) e.setAttribute("class", cls);
        svg.appendChild(e);
        return e;
      };
      set(mk("circle", "cv-ring"), { cx: 90, cy: 92, r: 62 });
      const equator = mk("path", "cv-ring");
      const axes = [0, 1, 2].map(() => mk("line", "cv-axis"));
      const drop1 = mk("line", "cv-drop");
      const drop2 = mk("line", "cv-drop");
      const arrow = mk("line", "cv-active");
      arrow.setAttribute("marker-end", "url(#cv-head)");
      const dot = mk("circle", "cv-zero");
      dot.setAttribute("r", 2);
      const label = mk("text", "cv-label");
      set(label, { x: 90, y: 178, "text-anchor": "middle" });
      label.textContent = name;
      const sub = mk("text", "cv-sub");
      set(sub, { x: 90, y: 196, "text-anchor": "middle" });
      const cell = document.createElement("div");
      cell.className = "cv-cell";
      cell.appendChild(svg);
      grid.appendChild(cell);
      return { name, svg, equator, axes, drop1, drop2, arrow, dot, label, sub };
    });

    const draw = () => {
      const o = project([0, 0, 0]);
      const eq = [];
      for (let k = 0; k <= 48; k++) {
        const t = (k / 48) * 2 * Math.PI;
        const p = project([Math.cos(t), Math.sin(t), 0]);
        eq.push((k ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1));
      }
      const eqPath = eq.join(" ");
      const axisEnds = [[1.05, 0, 0], [0, 1.05, 0], [0, 0, 1.05]].map(project);
      plots.forEach((pl, j) => {
        pl.equator.setAttribute("d", eqPath);
        pl.axes.forEach((ax, a) => set(ax, { x1: o[0], y1: o[1], x2: axisEnds[a][0], y2: axisEnds[a][1] }));
        const v = current[j];
        const long = Math.hypot(v[0], v[1], v[2]) > 0.3;
        const tip = project(v);
        const foot = project([v[0], v[1], 0]);
        pl.arrow.setAttribute("class", long ? "cv-active" : "cv-faint");
        pl.arrow.setAttribute("marker-end", long ? "url(#cv-head)" : "url(#cv-head-small)");
        pl.drop1.style.display = long ? "" : "none";
        pl.drop2.style.display = long ? "" : "none";
        set(pl.arrow, { x1: o[0], y1: o[1], x2: tip[0], y2: tip[1] });
        set(pl.drop1, { x1: o[0], y1: o[1], x2: foot[0], y2: foot[1] });
        set(pl.drop2, { x1: foot[0], y1: foot[1], x2: tip[0], y2: tip[1] });
        set(pl.dot, { cx: o[0], cy: o[1] });
        const present = CV_SCENES[scene].vectors[pl.name] != null;
        pl.label.setAttribute("class", "cv-label" + (present ? " on" : ""));
        pl.sub.textContent = present ? "present" : "absent";
        pl.svg.setAttribute("aria-label", pl.name + ": " + (present ? "present" : "absent") + " in this scene");
      });
    };

    const renderTabs = () => {
      tabsEl.innerHTML = "";
      CV_SCENES.forEach((sc, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.innerHTML = crSceneSVG(sc.view) + "<span>" + sc.name + "</span>";
        b.setAttribute("aria-pressed", String(i === scene));
        b.addEventListener("click", () => go(i));
        tabsEl.appendChild(b);
      });
    };

    const go = (s) => {
      scene = s;
      renderTabs();
      const to = target(s);
      if (anim) cancelAnimationFrame(anim);
      if (reduce || !current) { current = to; draw(); return; }
      const from = current.map((v) => v.slice());
      const t0 = performance.now();
      const step = (now) => {
        const k = Math.min(1, (now - t0) / 700);
        const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        current = from.map((a, j) => a.map((x, i) => x + (to[j][i] - x) * e));
        draw();
        if (k < 1) anim = requestAnimationFrame(step);
      };
      anim = requestAnimationFrame(step);
    };

    let dragX = null;
    grid.addEventListener("pointerdown", (e) => { dragX = e.clientX; grid.setPointerCapture(e.pointerId); });
    grid.addEventListener("pointermove", (e) => {
      if (dragX === null) return;
      yaw += (e.clientX - dragX) * 0.01;
      dragX = e.clientX;
      draw();
    });
    const endDrag = () => { dragX = null; };
    grid.addEventListener("pointerup", endDrag);
    grid.addEventListener("pointercancel", endDrag);

    go(0);
  }
}
