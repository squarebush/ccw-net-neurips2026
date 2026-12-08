const DATA = window.CCW_DATA;
const DOMAIN_ORDER = ["carracing", "aircraft"];
const state = { domain: DOMAIN_ORDER[0], model: 0, combination: 0 };

const domainTabs = document.getElementById("domain-tabs");
const modelTabs = document.getElementById("model-tabs");
const combinationSelect = document.getElementById("combination-select");
const chart = document.getElementById("chart");
const readout = document.getElementById("readout");

const fmt = (v) => v.toFixed(1);
const show = (combination) => combination.replace("+", " + ");

function tabs(el, items, current, onPick) {
  el.innerHTML = "";
  items.forEach((item) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = item.label;
    b.setAttribute("aria-pressed", String(item.key === current));
    b.addEventListener("click", () => onPick(item.key));
    el.appendChild(b);
  });
}

function render() {
  const domain = DATA[state.domain];
  const model = domain.models[state.model];
  const row = model.rows[state.combination];

  tabs(domainTabs, DOMAIN_ORDER.map((k) => ({ key: k, label: DATA[k].name })), state.domain, (k) => {
    state.domain = k; state.combination = 0; render();
  });
  tabs(modelTabs, domain.models.map((m, i) => ({ key: i, label: m.name })), state.model, (k) => {
    state.model = k; render();
  });
  combinationSelect.innerHTML = "";
  model.rows.forEach((r, i) => {
    const o = document.createElement("option");
    o.value = String(i);
    o.textContent = show(r.combination);
    o.selected = i === state.combination;
    combinationSelect.appendChild(o);
  });

  let html = '<div class="axis"><span></span><div class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div><span></span></div>';
  domain.concepts.forEach((concept, j) => {
    const v = row.effect[j];
    const ci = row.interval[j];
    const lo = Math.max(0, v - ci);
    const hi = Math.min(100, v + ci);
    const active = row.active.includes(concept);
    html += `<div class="bar-row${active ? " active" : ""}"><span class="bar-name">${concept}</span>` +
      `<div class="track"><div class="fill" style="width:${v}%"></div><div class="ci" style="left:${lo}%;width:${hi - lo}%"></div></div>` +
      `<span class="bar-val">${fmt(v)} <span class="pm">± ${fmt(ci)}</span></span></div>`;
  });
  // With two or more active concepts, stack the active bars and the inactive bars to show what each
  // group carries together. The inactive share is 100 minus the active share, with the same interval,
  // as in the paper's All Inactive column.
  const activeIdx = domain.concepts.map((c, j) => j).filter((j) => row.active.includes(domain.concepts[j]));
  if (activeIdx.length > 1) {
    const inactiveIdx = domain.concepts.map((c, j) => j).filter((j) => !activeIdx.includes(j));
    const total = (name, idx, share, cls) => {
      let left = 0;
      let segs = "";
      idx.forEach((j, n) => {
        segs += `<div class="seg${n ? " alt" : ""}" style="left:${left}%;width:${row.effect[j]}%" title="${domain.concepts[j]} ${fmt(row.effect[j])}%"><span>${domain.concepts[j]}</span></div>`;
        left += row.effect[j];
      });
      const lo = Math.max(0, share - row.activeInterval);
      const hi = Math.min(100, share + row.activeInterval);
      return `<div class="bar-row total ${cls}"><span class="bar-name">${name}</span>` +
        `<div class="track">${segs}<div class="ci" style="left:${lo}%;width:${hi - lo}%"></div></div>` +
        `<span class="bar-val">${fmt(share)} <span class="pm">± ${fmt(row.activeInterval)}</span></span></div>`;
    };
    html += total("Active total", activeIdx, row.activeShare, "active-total");
    html += total("Inactive total", inactiveIdx, 100 - row.activeShare, "inactive-total");
  }
  chart.innerHTML = html;

  readout.innerHTML =
    `<div><span class="big accent">${fmt(row.activeShare)}%</span><span class="sub">carried by the active concepts in ${show(row.combination)}</span></div>` +
    `<div><span class="big">${fmt(model.overall)}%</span><span class="sub">across all concept combinations (± ${fmt(model.overallInterval)})</span></div>` +
    `<div><span class="big">${fmt(domain.evenSplit)}%</span><span class="sub">if the effect were spread evenly over the ${domain.concepts.length} concepts</span></div>`;
}

combinationSelect.addEventListener("change", () => {
  state.combination = Number(combinationSelect.value);
  render();
});

document.getElementById("copy-bib").addEventListener("click", async (e) => {
  const pre = document.getElementById("bibtex");
  try {
    await navigator.clipboard.writeText(pre.textContent);
    e.target.textContent = "Copied";
  } catch (err) {
    const range = document.createRange();
    range.selectNodeContents(pre);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    e.target.textContent = "Selected, press Ctrl+C";
  }
  setTimeout(() => { e.target.textContent = "Copy"; }, 2200);
});

render();
