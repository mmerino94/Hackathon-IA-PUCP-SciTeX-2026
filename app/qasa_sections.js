(() => {
  const $ = (selector) => document.querySelector(selector);
  const zone = $("#zone");
  const night = $("#night");
  const threshold = $("#threshold");
  const dateInput = $("#date");
  const status = $("#status");
  const error = $("#error");
  const view = document.body.dataset.qasaView;
  let payload = null;
  let requestId = 0;

  function bind(name, value) {
    document.querySelectorAll(`[data-bind="${name}"]`).forEach((element) => { element.textContent = value; });
  }

  const number = (value, digits = 1) => Number.isFinite(value) ? value.toFixed(digits) : "—";
  const celsius = (value) => Number.isFinite(value) ? `${number(value)} °C` : "—";

  function drawChart(canvasId, data, windChill = false) {
    const canvas = document.getElementById(canvasId);
    const context = canvas.getContext("2d");
    const width = canvas.width, height = canvas.height;
    const left = 46, right = width - 18, top = 18, bottom = height - 34;
    const points = data.timeline;
    const values = points.flatMap((point) => [point.temperatureC, windChill && point.windChillC]).filter(Number.isFinite);
    if (!values.length) return;
    let min = Math.min(...values, data.thresholdC) - 2;
    let max = Math.max(...values, data.thresholdC) + 2;
    if (max - min < 5) { max += 2; min -= 2; }
    const x = (index) => left + index * (right - left) / Math.max(1, points.length - 1);
    const y = (value) => bottom - (value - min) * (bottom - top) / (max - min);

    context.clearRect(0, 0, width, height);
    context.font = "12px Manrope, sans-serif";
    context.strokeStyle = "#e5ebf0";
    context.fillStyle = "#55657a";
    for (let tick = 0; tick < 5; tick++) {
      const value = min + (max - min) * tick / 4;
      const py = y(value);
      context.beginPath(); context.moveTo(left, py); context.lineTo(right, py); context.stroke();
      context.fillText(`${value.toFixed(0)}°`, 4, py + 4);
    }
    const step = (right - left) / Math.max(2, points.length - 1);
    points.forEach((point, index) => {
      if (Number.isFinite(point.temperatureC) && point.temperatureC < data.thresholdC) {
        context.fillStyle = "rgba(191,85,77,.12)";
        context.fillRect(x(index) - step / 2, top, step, bottom - top);
      }
    });
    context.setLineDash([5, 5]);
    context.strokeStyle = "#bf554d";
    context.beginPath(); context.moveTo(left, y(data.thresholdC)); context.lineTo(right, y(data.thresholdC)); context.stroke();
    context.setLineDash([]);

    const plot = (key, color, lineWidth) => {
      context.beginPath();
      let started = false;
      points.forEach((point, index) => {
        const value = point[key];
        if (!Number.isFinite(value)) { started = false; return; }
        if (!started) { context.moveTo(x(index), y(value)); started = true; }
        else context.lineTo(x(index), y(value));
      });
      context.strokeStyle = color; context.lineWidth = lineWidth;
      context.lineJoin = "round"; context.lineCap = "round"; context.stroke();
    };
    plot("temperatureC", "#1e5aa8", 3);
    if (windChill) plot("windChillC", "#537a63", 2);
    points.forEach((point, index) => {
      if (index % 2 === 0 || index === points.length - 1) {
        context.fillStyle = "#55657a"; context.fillText(point.time, x(index) - 15, height - 10);
      }
    });
  }

  function drawHours(data) {
    const body = $("#hourly");
    body.replaceChildren(...data.timeline.map((point) => {
      const row = document.createElement("tr");
      if (Number.isFinite(point.temperatureC) && point.temperatureC < data.thresholdC) row.className = "is-critical";
      [
        point.time,
        celsius(point.temperatureC),
        `${number(point.humidityPct, 0)}%`,
        `${number(point.windKmh)} km/h`,
        celsius(point.dewPointC),
        celsius(point.windChillC),
      ].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      });
      return row;
    }));
  }

  function render(data) {
    payload = data;
    const currentNight = String(data.nightIndex);
    night.replaceChildren(...data.nights.map((label, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = label;
      option.selected = String(index) === currentNight;
      return option;
    }));
    bind("zone", data.zone);
    bind("night", data.night);
    bind("mode", data.mode);
    bind("minimum", celsius(data.minimumC));
    bind("minimum-hour", `${String(data.minimumHour).padStart(2, "0")}:00`);
    bind("probability0", Number.isFinite(data.probability0) ? `${Math.round(data.probability0 * 100)}%` : "—");
    bind("probability3", Number.isFinite(data.probability3) ? `${Math.round(data.probability3 * 100)}%` : "—");
    bind("risk", data.risk);
    bind("action", data.action);
    bind("preparation", data.window.preparation || "No identificada");
    bind("intervals", data.window.intervals.length
      ? data.window.intervals.map((part) => `${part.start}–${part.end} (${part.hours} h)`).join(" · ")
      : "Sin cruce del umbral");
    bind("safe-exit", data.window.safeExit || "No identificada");
    bind("frost-type", data.thermal.frostType);
    bind("frost-detail", data.thermal.frostDetail);
    bind("wind-max", `${number(data.thermal.windMaxKmh, 0)} km/h`);
    bind("wind-chill", celsius(data.thermal.windChillMinC));
    bind("dew-point", celsius(data.thermal.dewPointMinC));
    bind("humidity-zero", Number.isFinite(data.thermal.humidityBelowZeroPct)
      ? `${number(data.thermal.humidityBelowZeroPct, 0)}%` : "No hay horas bajo cero");
    if ($("#temperature-chart")) drawChart("temperature-chart", data);
    if (view === "stress") drawChart("stress-chart", data, true);
    drawHours(data);
  }

  async function load() {
    const thisRequest = ++requestId;
    status.dataset.state = "loading";
    status.textContent = "Actualizando el pronóstico";
    error.hidden = true;
    const params = new URLSearchParams({
      zone: zone.value,
      night: night.value || "0",
      threshold: threshold.value,
    });
    if (dateInput.value) params.set("date", dateInput.value);
    try {
      const response = await fetch(`/api/forecast?${params}`, { headers: { Accept: "application/json" } });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `Error HTTP ${response.status}`);
      if (thisRequest !== requestId) return;
      render(result);
      status.dataset.state = "ready";
      status.textContent = `Motor ${result.mode}`;
    } catch (reason) {
      if (thisRequest !== requestId) return;
      status.dataset.state = "error";
      status.textContent = "Pronóstico no disponible";
      error.textContent = `No se pudo cargar el pronóstico: ${reason.message}`;
      error.hidden = false;
    }
  }

  [zone, night, threshold, dateInput].forEach((control) => control.addEventListener("change", load));
  load();
})();
