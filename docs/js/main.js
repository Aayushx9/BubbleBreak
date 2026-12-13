(() => {
  const csvUrl = "./data/simulation-timeline.csv";
  const summaryUrl = "./data/simulation-summary.json";
  const slider = document.querySelector("#round-slider");
  const metricSelect = document.querySelector("#metric-select");
  const policySelect = document.querySelector("#policy-select");
  const chart = document.querySelector("#timeline-chart");
  const state = document.querySelector("#data-state");
  const stateLabel = document.querySelector("#state-label");
  const ns = "http://www.w3.org/2000/svg";
  const meta = {
    mean_user_topic_entropy_bits: { label: "Mean user topic entropy", unit: "bits", help: "Higher entropy means more topic spread" },
    topic_entropy_bits: { label: "System topic entropy", unit: "bits", help: "Entropy of total item-topic exposure" },
    exposure_gini: { label: "Exposure Gini", unit: "index", help: "Lower values mean more even item exposure" },
    item_concentration: { label: "Item concentration", unit: "index", help: "Herfindahl concentration of item exposure" },
    engagement_rate: { label: "Engagement proxy", unit: "fraction", help: "Fraction of synthetic users who clicked" },
  };
  let rows = [];
  let rawCsv = "";
  let summary = null;

  function parseCsv(text) {
    const lines = text.trim().split(/\r?\n/);
    if (lines.length < 2) throw new Error("The saved simulation CSV has no round records.");
    const headers = lines.shift().split(",");
    const required = ["round", "policy", ...Object.keys(meta)];
    if (required.some((key) => !headers.includes(key))) throw new Error("The simulation CSV is missing required metric columns.");
    return lines.map((line) => {
      const cells = line.split(",");
      const row = Object.fromEntries(headers.map((key, index) => [key, cells[index]]));
      for (const key of required.filter((item) => item !== "policy")) row[key] = Number(row[key]);
      return row;
    }).filter((row) => Number.isFinite(row.round) && ["engagement", "diversity-aware"].includes(row.policy));
  }

  function svgElement(name, attrs = {}) {
    const node = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
    return node;
  }

  function format(key, value) {
    if (!Number.isFinite(value)) return "—";
    return key === "engagement_rate" ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
  }

  function roundRecord(policy, round) {
    return rows.find((row) => row.policy === policy && row.round === round);
  }

  function renderChart() {
    const metric = metricSelect.value;
    const selectedRound = Number(slider.value);
    const focus = policySelect.value;
    const series = ["engagement", "diversity-aware"].map((policy) => ({
      policy,
      data: rows.filter((row) => row.policy === policy).sort((a, b) => a.round - b.round),
    }));
    const values = series.flatMap((item) => item.data.map((row) => row[metric]));
    if (!values.length) throw new Error("No observations are available for this metric.");
    const min = Math.min(...values);
    const max = Math.max(...values);
    const spread = Math.max(max - min, Math.abs(max) * 0.08, 0.04);
    const yMin = min - spread * 0.18;
    const yMax = max + spread * 0.18;
    const left = 62, right = 18, top = 22, bottom = 38;
    const width = 920, height = 360;
    const plotW = width - left - right, plotH = height - top - bottom;
    const x = (round) => left + ((round - 1) / Math.max(Number(slider.max) - 1, 1)) * plotW;
    const y = (value) => top + ((yMax - value) / (yMax - yMin)) * plotH;
    const children = [chart.querySelector("title")];
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = yMin + (yMax - yMin) * tick / 4;
      const yy = y(value);
      children.push(svgElement("line", { x1: left, y1: yy, x2: width - right, y2: yy, class: "grid-line" }));
      const label = svgElement("text", { x: left - 10, y: yy + 4, "text-anchor": "end", class: "axis-label" });
      label.textContent = value.toFixed(2);
      children.push(label);
    }
    [1, 6, 12, 18, Number(slider.max)].forEach((round) => {
      const label = svgElement("text", { x: x(round), y: height - 10, "text-anchor": "middle", class: "axis-label" });
      label.textContent = String(round).padStart(2, "0");
      children.push(label);
    });
    children.push(svgElement("line", { x1: x(selectedRound), y1: top, x2: x(selectedRound), y2: height - bottom, class: "selected-guide" }));

    for (const item of series) {
      const classSuffix = item.policy === "engagement" ? "engagement" : "diversity";
      const opacity = focus === "both" || focus === item.policy ? 1 : .17;
      const d = item.data.map((row, index) => `${index ? "L" : "M"}${x(row.round).toFixed(2)},${y(row[metric]).toFixed(2)}`).join(" ");
      children.push(svgElement("path", { d, class: `series-line series-${classSuffix}`, opacity }));
      for (const row of item.data) {
        const dot = svgElement("circle", { cx: x(row.round), cy: y(row[metric]), r: row.round === selectedRound ? 6.3 : 3.4, fill: item.policy === "engagement" ? "#4169b4" : "#df765c", class: "series-dot", opacity, tabindex: 0, role: "button", "aria-label": `${item.policy}, round ${row.round}, ${meta[metric].label}: ${format(metric, row[metric])}` });
        const title = svgElement("title");
        title.textContent = `${item.policy} · round ${row.round} · ${meta[metric].label}: ${format(metric, row[metric])}`;
        dot.append(title);
        dot.addEventListener("click", () => { slider.value = String(row.round); updateReadout(); });
        dot.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") { event.preventDefault(); slider.value = String(row.round); updateReadout(); }
        });
        children.push(dot);
      }
    }
    chart.replaceChildren(...children);
    chart.setAttribute("aria-label", `${meta[metric].label} across ${slider.max} saved rounds for both policies; selected round ${selectedRound}.`);
    document.querySelector("#metric-unit").textContent = meta[metric].help;
  }

  function updateReadout() {
    const round = Number(slider.value);
    const engagement = roundRecord("engagement", round);
    const diversity = roundRecord("diversity-aware", round);
    if (!engagement || !diversity) return;
    document.querySelector("#round-value").value = String(round);
    document.querySelector("#readout-round").textContent = String(round).padStart(2, "0");
    document.querySelector("#eng-entropy").textContent = `${format("mean_user_topic_entropy_bits", engagement.mean_user_topic_entropy_bits)} bits`;
    document.querySelector("#div-entropy").textContent = `${format("mean_user_topic_entropy_bits", diversity.mean_user_topic_entropy_bits)} bits`;
    document.querySelector("#eng-gini").textContent = format("exposure_gini", engagement.exposure_gini);
    document.querySelector("#div-gini").textContent = format("exposure_gini", diversity.exposure_gini);
    document.querySelector("#eng-concentration").textContent = format("item_concentration", engagement.item_concentration);
    document.querySelector("#div-concentration").textContent = format("item_concentration", diversity.item_concentration);
    document.querySelector("#eng-engagement").textContent = format("engagement_rate", engagement.engagement_rate);
    document.querySelector("#div-engagement").textContent = format("engagement_rate", diversity.engagement_rate);
    const entropyDelta = diversity.mean_user_topic_entropy_bits - engagement.mean_user_topic_entropy_bits;
    const giniDelta = diversity.exposure_gini - engagement.exposure_gini;
    const clickDelta = (diversity.engagement_rate - engagement.engagement_rate) * 100;
    document.querySelector("#delta-note").textContent = `At round ${round}: entropy ${entropyDelta >= 0 ? "+" : ""}${entropyDelta.toFixed(3)} bits · Gini ${giniDelta >= 0 ? "+" : ""}${giniDelta.toFixed(3)} · click proxy ${clickDelta >= 0 ? "+" : ""}${clickDelta.toFixed(1)} points.`;
    document.querySelector("#readout-title").textContent = round < 6 ? "A first look at the feed." : round < 17 ? "The feedback loop is underway." : "Exposure shifts as interests drift.";
    document.querySelector("#readout-copy").textContent = "Both rows show measurements from the same saved round; the policies differ only in their ranking rule.";
    renderChart();
  }

  function fail(error) {
    state.classList.add("is-error");
    stateLabel.textContent = error.message || "Experiment data unavailable.";
    chart.replaceChildren(Object.assign(svgElement("text", { x: 460, y: 170, "text-anchor": "middle", class: "chart-message" }), { textContent: "Saved Python results could not be loaded." }));
    document.querySelector("#final-summary-text").textContent = "Run `python -m src.demo` to regenerate the experiment files.";
  }

  async function init() {
    try {
      const [csvResponse, summaryResponse] = await Promise.all([fetch(csvUrl), fetch(summaryUrl)]);
      if (!csvResponse.ok || !summaryResponse.ok) throw new Error("Saved experiment files are unavailable.");
      rawCsv = await csvResponse.text();
      summary = await summaryResponse.json();
      rows = parseCsv(rawCsv);
      const rounds = [...new Set(rows.map((row) => row.round))].sort((a, b) => a - b);
      if (rows.length !== rounds.length * 2 || rounds.length < 2) throw new Error("The saved policy/round records are incomplete.");
      slider.max = String(rounds.length);
      slider.value = String(rounds.length);
      slider.disabled = false; metricSelect.disabled = false; policySelect.disabled = false;
      document.querySelector("#download-data").disabled = false;
      stateLabel.textContent = `Saved Python data loaded · ${rounds.length} rounds`;
      const final = summary["diversity-aware"];
      const base = summary.engagement;
      document.querySelector("#final-summary-text").textContent = `Final mean user entropy ${base.mean_user_topic_entropy_bits.toFixed(3)} → ${final.mean_user_topic_entropy_bits.toFixed(3)} bits; exposure Gini ${base.exposure_gini.toFixed(3)} → ${final.exposure_gini.toFixed(3)}; engagement proxy ${base.engagement_rate.toFixed(3)} → ${final.engagement_rate.toFixed(3)}.`;
      updateReadout();
    } catch (error) { fail(error); }
  }

  slider.addEventListener("input", updateReadout);
  metricSelect.addEventListener("change", updateReadout);
  policySelect.addEventListener("change", updateReadout);
  document.querySelector("#download-data").addEventListener("click", () => {
    if (!rawCsv) return;
    const blob = new Blob([rawCsv], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob); link.download = "bubblebreak-simulation-timeline.csv";
    link.click(); URL.revokeObjectURL(link.href);
  });
  init();
})();
