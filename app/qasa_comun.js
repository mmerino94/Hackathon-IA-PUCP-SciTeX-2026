/* Qasa · lo común de las tres pantallas: API, modo demostración, formatos, niveles, escala de color y dibujo de campos. */
(() => {
  const Q = {};
  // ---------- modo demostración: ?fecha=AAAA-MM-DD usa el GFS de ese día (por ejemplo, la helada del 21 de julio de 2024)
  const params = new URLSearchParams(location.search);
  Q.fecha = /^\d{4}-\d{2}-\d{2}$/.test(params.get("fecha") || "") ? params.get("fecha") : "";
  Q.api = async (ruta, extra = {}) => {
    const p = new URLSearchParams(extra);
    if (Q.fecha) p.set("date", Q.fecha);
    const r = await fetch(`${ruta}${p.toString() ? "?" + p : ""}`, { headers: { Accept: "application/json" } });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
    return d;
  };
  Q.conFecha = (url) => Q.fecha ? url + (url.includes("?") ? "&" : "?") + "fecha=" + Q.fecha : url;

  // ---------- formatos (punto decimal, coma de miles, «°C» con espacio)
  Q.grados = (v, d = 0) => !Number.isFinite(v) ? "—" : (v < -0.05 && Math.abs(v).toFixed(d) !== (0).toFixed(d) ? "−" : "") + Math.abs(v).toFixed(d) + "°";
  Q.gradosC = (v, d = 1) => !Number.isFinite(v) ? "—" : (v < 0 ? "−" : "") + Math.abs(v).toFixed(d) + " °C";
  Q.pct = (p) => !Number.isFinite(p) ? "—" : p > 0.995 ? "> 99 %" : p < 0.005 ? "< 1 %" : `${Math.round(p * 100)} %`;
  Q.miles = (n) => Math.round(n).toLocaleString("en-US");
  Q.alt = (m) => `${Q.miles(Math.round(m / 10) * 10)} m`;
  Q.actualizado = (iso) => {
    if (!iso) return "";
    const d = new Date(iso), o = { timeZone: "America/Lima" };
    return d.toLocaleDateString("es-PE", { ...o, weekday: "long", day: "numeric", month: "long" }) + ", "
      + d.toLocaleTimeString("es-PE", { ...o, hour: "numeric", minute: "2-digit", hour12: true });
  };
  const DIAS = { lun: "lunes", mar: "martes", "mié": "miércoles", jue: "jueves", vie: "viernes", "sáb": "sábado", dom: "domingo" };
  const MESES = { ene: "enero", feb: "febrero", mar: "marzo", abr: "abril", may: "mayo", jun: "junio", jul: "julio", ago: "agosto", set: "setiembre", sep: "setiembre", oct: "octubre", nov: "noviembre", dic: "diciembre" };
  Q.nocheLarga = (et) => et.replace(/\b(lun|mar|mié|jue|vie|sáb|dom)\b/g, (d) => DIAS[d]).replace(/ (ene|feb|mar|abr|may|jun|jul|ago|set|sep|oct|nov|dic)$/, (m, x) => ` de ${MESES[x]}`);
  Q.mayus = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  // ---------- zonas y niveles (la escala única del servidor)
  Q.CORTO = { "Puna de Cátac (Pachacoto)": "Puna de Cátac", "Cordillera Negra (Punta Callán)": "Punta Callán" };
  Q.corto = (z) => Q.CORTO[z] || z;
  Q.NIVELES = ["Sin aviso", "Atención", "Helada", "Helada fuerte"];
  Q.FRASE = { "Sin aviso": "No hiela", "Atención": "Puede helar", "Helada": "Hiela", "Helada fuerte": "Hiela fuerte" };
  Q.COLOR_NIVEL = ["rgba(0,0,0,0)", "#F2C14E", "#E07A35", "#A23B47"];
  // pueblos de referencia para ubicarse en el mapa (coordenadas aproximadas)
  Q.PUEBLOS = [["Caraz", -9.048, -77.81], ["Yungay", -9.139, -77.745], ["Carhuaz", -9.282, -77.646], ["Huaraz", -9.527, -77.528],
    ["Recuay", -9.722, -77.456], ["Cátac", -9.800, -77.430], ["Chiquián", -10.152, -77.157], ["Aija", -9.781, -77.611]];

  // ---------- escala de temperatura: frío azul, 0 °C crema, templado ocre (la misma en el mapa y en la lupa)
  const PARADAS = [[-8, [12, 35, 64]], [-4, [30, 90, 168]], [-1, [156, 195, 230]], [1, [245, 239, 230]], [5, [226, 192, 143]], [10, [201, 138, 75]], [16, [105, 69, 46]]];
  Q.colorT = (t) => {
    if (!Number.isFinite(t)) return [220, 220, 220];
    if (t <= PARADAS[0][0]) return PARADAS[0][1];
    for (let i = 1; i < PARADAS.length; i++) {
      const [t1, c1] = PARADAS[i], [t0, c0] = PARADAS[i - 1];
      if (t <= t1) { const f = (t - t0) / (t1 - t0); return c0.map((v, k) => Math.round(v + f * (c1[k] - v))); }
    }
    return PARADAS[PARADAS.length - 1][1];
  };

  // ---------- dibujo de un campo en la grilla de 3 km (fila 0 = sur). valor(r, c) → [r, g, b, a]
  // ventana = {r0, r1, c0, c1} en filas/columnas de la grilla de 3 km; la latitud crece con la fila.
  Q.dibujar = (canvas, filas, cols, color, ventana) => {
    const v = ventana || { r0: 0, r1: filas - 1, c0: 0, c1: cols - 1 };
    const nr = v.r1 - v.r0 + 1, nc = v.c1 - v.c0 + 1;
    const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
    const img = ctx.createImageData(nc, nr);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nc; j++) {
      const r = v.r1 - i, c = v.c0 + j, [R, G, B, A = 255] = color(r, c), k = (i * nc + j) * 4;
      img.data[k] = R; img.data[k + 1] = G; img.data[k + 2] = B; img.data[k + 3] = A;
    }
    const tmp = document.createElement("canvas"); tmp.width = nc; tmp.height = nr; tmp.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.clearRect(0, 0, W, H); ctx.drawImage(tmp, 0, 0, W, H);
  };
  // sombreado del relieve (luz del noroeste) a partir del DEM de la grilla, para el fondo del mapa
  Q.sombra = (dem, filas, cols) => {
    const s = new Float32Array(filas * cols), z = (r, c) => dem[Math.max(0, Math.min(filas - 1, r)) * cols + Math.max(0, Math.min(cols - 1, c))];
    for (let r = 0; r < filas; r++) for (let c = 0; c < cols; c++) {
      const dx = (z(r, c + 1) - z(r, c - 1)) / 6000, dy = (z(r + 1, c) - z(r - 1, c)) / 6000;
      s[r * cols + c] = Math.max(0, Math.min(1, 0.62 + 0.9 * (-dx * 0.7 + dy * 0.7) / Math.sqrt(1 + dx * dx + dy * dy)));
    }
    return s;
  };
  Q.cercano = (arr, v) => arr.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(arr[b] - v) ? i : b), 0);

  // ---------- cabecera: pantalla actual, enlaces que conservan la demostración y franja de demostración
  Q.cabecera = (demoDate) => {
    document.querySelectorAll(".q-nav a, a[data-conserva]").forEach((a) => { a.href = Q.conFecha(a.getAttribute("href").split("?")[0]); });
    const f = document.getElementById("q-demo");
    if (!f) return;
    const aqui = location.pathname + location.hash;
    if (Q.fecha) {
      f.querySelector(".q-in").innerHTML = `<span class="q-chip-demo">DEMOSTRACIÓN</span><span>Pronóstico con el GFS del <b>${Q.fecha.split("-").reverse().join("/")}</b>: una noche de helada real de la temporada seca.</span><a href="${location.pathname}">Volver al pronóstico de hoy →</a>`;
      f.hidden = false;   // en modo demostración se avisa siempre que no es el pronóstico de hoy
    }
    // sin demostración no hay franja: la portada ya ofrece «Ver una noche de helada real»
    void demoDate;
    void aqui;
  };
  // Telegram: el botón abre @qasa_heladas_bot ya suscrito a la zona que la persona está mirando
  // (t.me/<bot>?start=<zona>; el bot la marca y muestra el teclado para sumar otras)
  const CORTO_TG = { "Puna de Cátac (Pachacoto)": "Puna de Cátac", "Cordillera Negra (Punta Callán)": "Punta Callán" };
  const cortoTg = (z) => CORTO_TG[z] || z;
  const slugTg = (z) => cortoTg(z).normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase()
    .replace(/[^a-z0-9]+/g, " ").trim().split(/\s+/).join("-");
  Q.config = fetch("/api/config").then((r) => r.json()).catch(() => ({}));
  Q.config.then((c) => {
    Q.cabecera(c.demoDate);
    if (!c.telegram) return;
    const pintarTg = (zona) => document.querySelectorAll(".q-tg").forEach((box) => {
      box.classList.add("vivo");
      const a = box.querySelector("a.q-btn");
      if (a) {
        a.href = zona ? `${c.telegram}?start=${slugTg(zona)}` : c.telegram;
        a.textContent = zona ? `Recibir el aviso de ${cortoTg(zona)}` : "Abrir Qasa en Telegram";
      }
      const b = box.querySelector("b"); if (b) b.textContent = "Reciba este aviso en su celular por Telegram";
    });
    let guardada = null;
    try { guardada = localStorage.getItem("qasa-zona"); } catch (e) { /* sin almacenamiento */ }
    pintarTg(guardada);
    window.addEventListener("qasa-zona", (e) => pintarTg(e.detail));
  });
  window.Q = Q;
})();
