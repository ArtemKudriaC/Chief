(function (root) {
  "use strict";

  function formatTemp(tempC, unit) {
    const val = unit === "F" ? (tempC * 9) / 5 + 32 : tempC;
    return `${Math.round(val)}°`;
  }

  function initials(name) {
    const parts = String(name || "?")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (!parts.length) return "?";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function avatarHue(name) {
    let hash = 0;
    const str = String(name || "");
    for (let i = 0; i < str.length; i++) {
      hash = (hash * 31 + str.charCodeAt(i)) | 0;
    }
    return Math.abs(hash) % 360;
  }

  function skyGlyph(sky) {
    switch (sky) {
      case "clear_day": return "☀";
      case "clear_night": return "☾";
      case "partly_cloudy": return "⛅";
      case "rain": return "☂";
      case "snow": return "❄";
      case "storm": return "⚡";
      case "fog": return "〰";
      default: return "☁";
    }
  }

  function skyBackdropSvg(sky) {
    const id = `sky-${Math.random().toString(36).slice(2, 8)}`;
    switch (sky) {
      case "clear_day":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#3b82f6" stop-opacity="0.34"/>
              <stop offset="100%" stop-color="#f97316" stop-opacity="0.20"/>
            </linearGradient>
            <radialGradient id="${id}s" cx="82%" cy="22%" r="42%">
              <stop offset="0%" stop-color="#fbbf24" stop-opacity="0.45"/>
              <stop offset="100%" stop-color="#fbbf24" stop-opacity="0"/>
            </radialGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <rect width="360" height="120" fill="url(#${id}s)"/>
          <circle cx="298" cy="28" r="16" fill="#fde68a" fill-opacity="0.28"/>
        </svg>`;
      case "clear_night":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#1e1b4b" stop-opacity="0.58"/>
              <stop offset="100%" stop-color="#0f172a" stop-opacity="0.45"/>
            </linearGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <circle cx="298" cy="30" r="11" fill="#e2e8f0" fill-opacity="0.32"/>
          <circle cx="303" cy="27" r="10" fill="#1b1c36"/>
          <circle cx="250" cy="24" r="1.2" fill="#fff" fill-opacity="0.45"/>
          <circle cx="272" cy="48" r="1" fill="#fff" fill-opacity="0.35"/>
          <circle cx="330" cy="44" r="1.3" fill="#fff" fill-opacity="0.4"/>
          <circle cx="220" cy="36" r="1" fill="#fff" fill-opacity="0.28"/>
        </svg>`;
      case "rain":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#334155" stop-opacity="0.52"/>
              <stop offset="100%" stop-color="#1d4ed8" stop-opacity="0.22"/>
            </linearGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <g stroke="#93c5fd" stroke-opacity="0.28" stroke-width="1.3" stroke-linecap="round">
            <line x1="245" y1="22" x2="239" y2="38"/><line x1="268" y1="30" x2="262" y2="48"/>
            <line x1="292" y1="18" x2="286" y2="35"/><line x1="316" y1="28" x2="310" y2="46"/>
            <line x1="255" y1="54" x2="249" y2="70"/><line x1="284" y1="50" x2="278" y2="68"/>
            <line x1="328" y1="48" x2="322" y2="64"/>
          </g>
        </svg>`;
      case "snow":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#475569" stop-opacity="0.42"/>
              <stop offset="100%" stop-color="#93c5fd" stop-opacity="0.25"/>
            </linearGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <g fill="#f8fafc" fill-opacity="0.42">
            <circle cx="248" cy="28" r="2"/><circle cx="274" cy="46" r="1.6"/>
            <circle cx="298" cy="24" r="2.2"/><circle cx="322" cy="40" r="1.8"/>
            <circle cx="262" cy="68" r="1.7"/><circle cx="310" cy="64" r="2"/>
          </g>
        </svg>`;
      case "storm":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#1e1b4b" stop-opacity="0.62"/>
              <stop offset="100%" stop-color="#312e81" stop-opacity="0.34"/>
            </linearGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <path d="M294 20 L282 46 L293 46 L285 72 L308 40 L296 40 Z" fill="#fbbf24" fill-opacity="0.38"/>
        </svg>`;
      case "fog":
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <rect width="360" height="120" fill="#64748b" fill-opacity="0.22"/>
          <g stroke="#e2e8f0" stroke-opacity="0.2" stroke-width="5" stroke-linecap="round">
            <line x1="210" y1="34" x2="340" y2="34"/><line x1="232" y1="52" x2="332" y2="52"/>
            <line x1="220" y1="70" x2="345" y2="70"/>
          </g>
        </svg>`;
      default:
        return `<svg class="weather-sky" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="${id}g" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#64748b" stop-opacity="0.32"/>
              <stop offset="100%" stop-color="#334155" stop-opacity="0.24"/>
            </linearGradient>
          </defs>
          <rect width="360" height="120" fill="url(#${id}g)"/>
          <ellipse cx="288" cy="38" rx="34" ry="15" fill="#fff" fill-opacity="0.11"/>
          <ellipse cx="312" cy="44" rx="26" ry="12" fill="#fff" fill-opacity="0.09"/>
        </svg>`;
    }
  }

  function miniChartSvg(chart) {
    const values = Array.isArray(chart.values) ? chart.values : [];
    if (values.length < 2) return "";
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const W = 320;
    const H = 64;
    const padX = 6;
    const padY = 8;

    if (chart.kind === "sparkline") {
      const pts = values.map((v, i) => {
        const x = padX + (i / (values.length - 1)) * (W - padX * 2);
        const y = H - padY - ((v - min) / span) * (H - padY * 2);
        return [x, y];
      });
      const poly = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
      const area = `${pts[0][0].toFixed(1)},${H - padY} ${poly} ${pts[pts.length - 1][0].toFixed(1)},${H - padY}`;
      const [lx, ly] = pts[pts.length - 1];
      return `<svg class="mini-chart-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true">
        <polygon points="${area}" fill="var(--accent-ember)" fill-opacity="0.14"/>
        <polyline points="${poly}" fill="none" stroke="var(--accent-ember)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="3" fill="var(--accent-ember)"/>
      </svg>`;
    }

    // Bar chart
    const baseMin = min >= 0 ? 0 : min;
    const barSpan = max - baseMin || 1;
    const gap = 6;
    const barW = Math.max(6, (W - padX * 2 - gap * (values.length - 1)) / values.length);
    const rects = values
      .map((v, i) => {
        const ratio = Math.max(0.08, (v - baseMin) / barSpan);
        const bh = ratio * (H - padY * 2);
        const x = padX + i * (barW + gap);
        const y = H - padY - bh;
        const opacity = i === values.length - 1 ? "0.95" : "0.52";
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="var(--accent-ember)" fill-opacity="${opacity}"/>`;
      })
      .join("");
    return `<svg class="mini-chart-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true">${rects}</svg>`;
  }

  /**
   * Pure deterministic card stack state reducer (for unit testing & predictable HUD transitions).
   */
  function cardStackReducer(stack, event, maxCards = 4) {
    const next = [...stack];
    if (event.type === "clear") return [];
    if (event.type === "clear_stale") return next.filter((c) => c.kind === "confirm");
    if (event.type === "dismiss") return next.filter((c) => c.id !== event.id);
    if (event.type === "upsert") {
      const idx = next.findIndex((c) => c.id === event.card.id);
      if (idx >= 0) next[idx] = event.card;
      else next.unshift(event.card);
      return next.slice(0, maxCards);
    }
    return next;
  }

  function makeEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function renderLinkActions(actions, ctx) {
    const row = makeEl("div", "actions");
    for (const act of actions) {
      const style = act.style === "danger" ? "danger" : act.style === "primary" ? "primary" : "secondary";
      const btn = makeEl("button", `btn ${style}`, act.label);
      btn.type = "button";
      btn.addEventListener("click", () => {
        if (act.url) ctx.openUrl(act.url);
        else if (act.prompt) ctx.sendPrompt(act.prompt);
      });
      row.append(btn);
    }
    return row;
  }

  const renderers = {
    weather(card, body, ctx) {
      let unit = "C";
      let tab = "hourly";

      const hero = makeEl("div", "weather-hero");
      hero.innerHTML = skyBackdropSvg(card.sky);

      const heroMain = makeEl("div", "weather-hero-main");
      const left = makeEl("div", "weather-left");
      const tempEl = makeEl("div", "weather-temp", formatTemp(card.temp_c, unit));
      const condEl = makeEl("div", "weather-cond", card.condition);
      const metaEl = makeEl("div", "weather-meta");
      left.append(tempEl, condEl, metaEl);

      const right = makeEl("div", "weather-right");
      const unitToggle = makeEl("div", "seg-group");
      const btnC = makeEl("button", "seg-btn is-active", "°C");
      const btnF = makeEl("button", "seg-btn", "°F");
      btnC.type = "button";
      btnF.type = "button";
      unitToggle.append(btnC, btnF);
      const hiLoEl = makeEl("div", "weather-hilo");
      right.append(unitToggle, hiLoEl);

      heroMain.append(left, right);
      hero.append(heroMain);

      const tabRow = makeEl("div", "weather-tabs");
      const segTabs = makeEl("div", "seg-group");
      const btnHourly = makeEl("button", "seg-btn is-active", "Hourly");
      const btnDaily = makeEl("button", "seg-btn", "7 days");
      btnHourly.type = "button";
      btnDaily.type = "button";
      segTabs.append(btnHourly, btnDaily);
      tabRow.append(segTabs);

      const forecastWrap = makeEl("div", "weather-forecast");

      function updateView() {
        tempEl.textContent = formatTemp(card.temp_c, unit);
        const parts = [`Feels ${formatTemp(card.feels_like_c, unit)}`];
        if (card.wind_kmh != null) parts.push(`${Math.round(card.wind_kmh)} km/h`);
        if (card.humidity_pct != null) parts.push(`${card.humidity_pct}%`);
        metaEl.textContent = parts.join(" · ");
        hiLoEl.textContent = `H:${formatTemp(card.high_c, unit)} L:${formatTemp(card.low_c, unit)}`;

        btnC.classList.toggle("is-active", unit === "C");
        btnF.classList.toggle("is-active", unit === "F");
        btnHourly.classList.toggle("is-active", tab === "hourly");
        btnDaily.classList.toggle("is-active", tab === "daily");

        forecastWrap.replaceChildren();
        if (tab === "hourly" && card.hourly?.length) {
          const strip = makeEl("div", "weather-hourly");
          for (const h of card.hourly) {
            const cell = makeEl("div", "hour-cell");
            cell.append(
              makeEl("span", "hour-time", h.label),
              makeEl("span", "hour-glyph", skyGlyph(h.sky)),
              makeEl("span", "hour-precip", h.precip_pct > 0 ? `${h.precip_pct}%` : ""),
              makeEl("span", "hour-temp", formatTemp(h.temp_c, unit))
            );
            strip.append(cell);
          }
          forecastWrap.append(strip);
        } else if (card.daily?.length) {
          const list = makeEl("div", "weather-daily");
          const weekMin = Math.min(...card.daily.map((d) => d.low_c));
          const weekMax = Math.max(...card.daily.map((d) => d.high_c));
          const range = weekMax - weekMin || 1;
          for (const d of card.daily) {
            const row = makeEl("div", "day-row");
            const barTrack = makeEl("div", "day-track");
            const barFill = makeEl("div", "day-fill");
            const startPct = ((d.low_c - weekMin) / range) * 100;
            const widthPct = Math.max(10, ((d.high_c - d.low_c) / range) * 100);
            barFill.style.insetInlineStart = `${startPct.toFixed(1)}%`;
            barFill.style.inlineSize = `${Math.min(100 - startPct, widthPct).toFixed(1)}%`;
            barTrack.append(barFill);
            row.append(
              makeEl("span", "day-label", d.label),
              makeEl("span", "day-glyph", skyGlyph(d.sky)),
              makeEl("span", "day-precip", d.precip_pct > 0 ? `${d.precip_pct}%` : ""),
              makeEl("span", "day-lo", formatTemp(d.low_c, unit)),
              barTrack,
              makeEl("span", "day-hi", formatTemp(d.high_c, unit))
            );
            list.append(row);
          }
          forecastWrap.append(list);
        }
        ctx.onResize();
      }

      btnC.addEventListener("click", () => { unit = "C"; updateView(); });
      btnF.addEventListener("click", () => { unit = "F"; updateView(); });
      btnHourly.addEventListener("click", () => { tab = "hourly"; updateView(); });
      btnDaily.addEventListener("click", () => { tab = "daily"; updateView(); });

      body.append(hero, tabRow, forecastWrap);
      updateView();
    },

    message_list(card, body, ctx) {
      let expanded = false;
      const list = makeEl("div", "msg-rows");
      const moreBtn = makeEl("button", "btn secondary msg-more");
      moreBtn.type = "button";

      function draw() {
        list.replaceChildren();
        const visible = expanded ? card.items : card.items.slice(0, 3);
        for (const item of visible) {
          const row = makeEl("button", "msg-row");
          row.type = "button";
          const av = makeEl("span", "msg-avatar", initials(item.sender));
          av.style.setProperty("--hue", String(avatarHue(item.sender)));
          if (item.unread) {
            av.append(makeEl("i", "unread-dot"));
          }
          const content = makeEl("div", "msg-content");
          const top = makeEl("div", "msg-top");
          top.append(makeEl("span", "msg-sender", item.sender));
          if (item.timestamp) top.append(makeEl("span", "msg-time", item.timestamp));
          const previewText = item.subject ? `${item.subject} — ${item.preview}` : item.preview;
          content.append(top, makeEl("div", "msg-preview", previewText));
          row.append(av, content);
          row.addEventListener("click", () => {
            const prompt = item.prompt
              || `Inspect the message from ${item.sender}${item.subject ? ` about "${item.subject}"` : ""}${card.app ? ` in ${card.app}` : ""}`;
            ctx.sendPrompt(prompt);
          });
          list.append(row);
        }
        if (card.items.length > 3) {
          moreBtn.hidden = false;
          moreBtn.textContent = expanded ? "Show fewer" : `Show all (${card.items.length})`;
        } else {
          moreBtn.hidden = true;
        }
        ctx.onResize();
      }

      moreBtn.addEventListener("click", () => {
        expanded = !expanded;
        draw();
      });

      body.append(list, moreBtn);
      draw();
    },

    message_detail(card, body, ctx) {
      const head = makeEl("div", "msg-detail-head");
      const av = makeEl("span", "msg-avatar", initials(card.sender));
      av.style.setProperty("--hue", String(avatarHue(card.sender)));
      const who = makeEl("div", "msg-detail-who");
      who.append(makeEl("div", "msg-sender", card.sender));
      const meta = [card.sender_meta, card.timestamp].filter(Boolean).join(" · ");
      if (meta) who.append(makeEl("div", "row-meta", meta));
      head.append(av, who);
      body.append(head);

      if (card.subject) {
        body.append(makeEl("div", "msg-subject", card.subject));
      }

      const textEl = makeEl("p", "body-text msg-body is-clamped", card.body);
      body.append(textEl);

      if (card.body.length > 180 || card.body.includes("\n")) {
        const toggle = makeEl("button", "summary-toggle", "Read full message ∨");
        toggle.type = "button";
        toggle.addEventListener("click", () => {
          const clamped = textEl.classList.toggle("is-clamped");
          toggle.textContent = clamped ? "Read full message ∨" : "Show less ∧";
          ctx.onResize();
        });
        body.append(toggle);
      }

      if (card.actions?.length) {
        body.append(renderLinkActions(card.actions, ctx));
      }
    },

    article(card, body, ctx) {
      const metaParts = [card.published, card.read_time].filter(Boolean);
      if (metaParts.length || card.url) {
        const metaRow = makeEl("div", "article-meta-row");
        if (metaParts.length) metaRow.append(makeEl("span", "row-meta", metaParts.join(" · ")));
        if (card.url) {
          const link = makeEl("button", "source-pill", `${window.ChiefMarkdown.domainLabel(card.url)} ↗`);
          link.type = "button";
          link.title = card.url;
          link.addEventListener("click", () => ctx.openUrl(card.url));
          metaRow.append(link);
        }
        body.append(metaRow);
      }

      body.append(makeEl("h3", "article-headline", card.headline));

      if (card.takeaways?.length) {
        const ul = makeEl("ul", "md-list article-points");
        for (const pt of card.takeaways) {
          ul.append(makeEl("li", null, pt));
        }
        body.append(ul);
      }

      if (card.excerpt) {
        const details = makeEl("details", "section");
        const summary = makeEl("summary", null);
        summary.append(ctx.chevron(), makeEl("span", null, "Full excerpt"));
        details.append(summary, makeEl("p", "inset", card.excerpt));
        details.addEventListener("toggle", () => ctx.onResize());
        body.append(details);
      }
    },

    custom(card, body, ctx) {
      if (card.subtitle) {
        body.append(makeEl("div", "subtitle", card.subtitle));
      }

      if (card.metrics?.length) {
        const grid = makeEl("div", `metric-grid cols-${Math.min(card.metrics.length, 4)}`);
        for (const m of card.metrics) {
          const tile = makeEl("div", "metric-tile");
          tile.append(makeEl("div", "metric-label", m.label), makeEl("div", "metric-value", m.value));
          if (m.delta) {
            const tone = m.tone === "positive" ? "pos" : m.tone === "negative" ? "neg" : "neu";
            tile.append(makeEl("div", `metric-delta ${tone}`, m.delta));
          }
          grid.append(tile);
        }
        body.append(grid);
      }

      if (card.chart) {
        const wrap = makeEl("div", "chart-box");
        if (card.chart.title) wrap.append(makeEl("div", "group-label", card.chart.title));
        const svgHost = makeEl("div", "chart-svg-host");
        svgHost.innerHTML = miniChartSvg(card.chart);
        wrap.append(svgHost);
        if (card.chart.labels?.length) {
          const labels = makeEl("div", "chart-labels");
          for (const lbl of card.chart.labels) {
            labels.append(makeEl("span", null, lbl));
          }
          wrap.append(labels);
        }
        body.append(wrap);
      }

      if (card.table && card.table.headers?.length) {
        const wrap = makeEl("div", "table-wrap");
        const table = makeEl("table", "card-table");
        const thead = document.createElement("thead");
        const htr = document.createElement("tr");
        for (const h of card.table.headers) htr.append(makeEl("th", null, h));
        thead.append(htr);
        table.append(thead);

        const tbody = document.createElement("tbody");
        for (const r of card.table.rows || []) {
          const tr = document.createElement("tr");
          for (const cell of r) tr.append(makeEl("td", null, cell));
          tbody.append(tr);
        }
        table.append(tbody);
        wrap.append(table);
        body.append(wrap);
      }

      if (card.sections?.length) {
        for (const sec of card.sections) {
          const details = makeEl("details", "section");
          details.open = Boolean(sec.open);
          const summary = makeEl("summary", null);
          summary.append(ctx.chevron(), makeEl("span", null, sec.label));
          const inner = makeEl("div", "inset custom-sec-body");
          if (sec.kv?.length) {
            const kvList = makeEl("dl", "kv-list");
            for (const [k, v] of sec.kv) {
              const row = makeEl("div", "kv-row");
              row.append(makeEl("dt", null, k), makeEl("dd", null, v));
              kvList.append(row);
            }
            inner.append(kvList);
          }
          if (sec.bullets?.length) {
            const ul = makeEl("ul", "md-list");
            for (const b of sec.bullets) ul.append(makeEl("li", null, b));
            inner.append(ul);
          }
          details.append(summary, inner);
          details.addEventListener("toggle", () => ctx.onResize());
          body.append(details);
        }
      }

      if (card.actions?.length) {
        body.append(renderLinkActions(card.actions, ctx));
      }
    },
  };

  const api = {
    formatTemp,
    initials,
    skyBackdropSvg,
    miniChartSvg,
    cardStackReducer,
    renderers,
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.ChiefCards = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
