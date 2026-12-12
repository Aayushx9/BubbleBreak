const slider = document.querySelector("#round-slider");
if (slider) {
  fetch("./data/simulation-timeline.csv")
    .then((response) => { if (!response.ok) throw new Error("Simulation CSV unavailable"); return response.text(); })
    .then((text) => {
      const lines = text.trim().split(/\r?\n/);
      const headers = lines.shift().split(",");
      const rows = lines.map((line) => {
        const values = line.split(",");
        return Object.fromEntries(headers.map((key, index) => [key, values[index]]));
      });
      const update = () => {
        const round = Number(slider.value);
        const diversity = rows.find((row) => Number(row.round) === round && row.policy === "diversity-aware");
        if (!diversity) return;
        document.querySelector("#round-label").value = String(round);
        document.querySelector("#metric-entropy").textContent = Number(diversity.mean_user_topic_entropy_bits).toFixed(3);
        document.querySelector("#metric-gini").textContent = Number(diversity.exposure_gini).toFixed(3);
        document.querySelector("#metric-engagement").textContent = Number(diversity.engagement_rate).toFixed(3);
      };
      slider.addEventListener("input", update);
      update();
    })
    .catch(() => { document.querySelector("#round-label").value = "not loaded"; });
}
