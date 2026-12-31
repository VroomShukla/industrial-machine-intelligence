(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const PAGE_PATHS = {
    overview: "/overview",
    "sensor-trends": "/sensor-trends",
    sessions: "/sessions",
    events: "/events",
    baselines: "/baselines",
    ml: "/ml",
    quality: "/quality",
  };
  const PAGE_TITLES = {
    overview: "Overview — Simulated Data Dashboard",
    "sensor-trends": "Sensor Trends — Simulated Data Dashboard",
    sessions: "Sessions / Utilization — Simulated Data Dashboard",
    events: "Events / Anomaly Timelines — Simulated Data Dashboard",
    baselines: "Statistical Baselines — Simulated Data Dashboard",
    ml: "ML / Comparisons — Simulated Data Dashboard",
    quality: "History / Data Quality — Simulated Data Dashboard",
  };
  const SENSOR_KEYS = [
    "spindle_speed",
    "vibration",
    "temperature",
    "current",
    "operating_load",
  ];
  const SENSOR_LABELS = {
    spindle_speed: "Spindle speed",
    vibration: "Vibration",
    temperature: "Temperature",
    current: "Current",
    operating_load: "Operating load",
  };
  const METHOD_OPTIONS = [
    { value: "", label: "No method (samples only)" },
    { value: "global_zscore", label: "Global z-score (Phase 3)" },
    { value: "robust_mad", label: "Robust median/MAD (Phase 3)" },
    { value: "rolling_robust", label: "Causal rolling robust (Phase 3)" },
    { value: "pca_reconstruction", label: "PCA reconstruction error (Phase 4)" },
    { value: "isolation_forest", label: "Isolation Forest (Phase 4)" },
    { value: "knn_distance", label: "kNN distance (Phase 4)" },
  ];

  const app = document.getElementById("app");
  const pages = new Map();
  let activeController = null;
  let renderToken = 0;

  class ApiError extends Error {
    constructor(status, code, message, details) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.code = code;
      const info = details && typeof details === "object" ? details : {};
      this.group = typeof info.group === "string" ? info.group : null;
      this.missing = Array.isArray(info.missing) ? info.missing.map(String) : [];
    }
  }

  function isAbort(error) {
    return Boolean(error) && error.name === "AbortError";
  }

  function appendChildren(node, children) {
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      if (child instanceof Node) {
        node.append(child);
      } else {
        node.append(document.createTextNode(String(child)));
      }
    }
  }

  function el(tag, attributes) {
    const node = document.createElement(tag);
    if (attributes) {
      for (const [name, value] of Object.entries(attributes)) {
        if (value === null || value === undefined || value === false) continue;
        if (name === "class") {
          node.className = value;
        } else if (name === "text") {
          node.textContent = value;
        } else if (name === "dataset") {
          Object.assign(node.dataset, value);
        } else if (name === "onClick") {
          node.addEventListener("click", value);
        } else if (name === "onChange") {
          node.addEventListener("change", value);
        } else if (value === true) {
          node.setAttribute(name, "");
        } else {
          node.setAttribute(name, String(value));
        }
      }
    }
    appendChildren(node, Array.prototype.slice.call(arguments, 2));
    return node;
  }

  function svgEl(tag, attributes) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attributes) {
      for (const [name, value] of Object.entries(attributes)) {
        if (value === null || value === undefined || value === false) continue;
        node.setAttribute(name, String(value));
      }
    }
    appendChildren(node, Array.prototype.slice.call(arguments, 2));
    return node;
  }

  function appendValue(node, value) {
    if (value === null || value === undefined) {
      node.append(document.createTextNode("—"));
    } else if (value instanceof Node) {
      node.append(value);
    } else if (Array.isArray(value)) {
      appendValue(node, value.join(", "));
    } else {
      node.append(document.createTextNode(String(value)));
    }
  }

  function formatNumber(value, digits) {
    const places = digits === undefined ? 3 : digits;
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    if (Number.isInteger(number) && Math.abs(number) < 1e15) {
      return number.toLocaleString("en-US");
    }
    return number.toLocaleString("en-US", { maximumFractionDigits: places });
  }

  function formatScore(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    if (number !== 0 && Math.abs(number) < 0.001) return number.toExponential(3);
    return formatNumber(number, 4);
  }

  function formatPercent(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    return formatNumber(number, 2) + "%";
  }

  function formatRate(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    return formatNumber(number * 100, 2) + "%";
  }

  function formatDuration(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return String(value);
    const absolute = Math.abs(number);
    if (absolute < 60) return formatNumber(number, 2) + " s";
    const total = Math.round(absolute);
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const seconds = total % 60;
    const sign = number < 0 ? "-" : "";
    if (hours > 0) return sign + hours + " h " + minutes + " min " + seconds + " s";
    return sign + minutes + " min " + seconds + " s";
  }

  function formatRaw(value) {
    if (value === null || value === undefined || value === "") return "—";
    return String(value);
  }

  function formatList(value) {
    if (Array.isArray(value)) return value.length ? value.join(", ") : "—";
    if (value === null || value === undefined || value === "") return "—";
    return String(value);
  }

  function formatBool(value) {
    if (value === true) return "Yes";
    if (value === false) return "No";
    return "—";
  }

  function sensorLabel(name) {
    return SENSOR_LABELS[name] || String(name).replace(/_/g, " ");
  }

  function formatTimestamp(value) {
    return formatRaw(value);
  }

  async function fetchJson(url, options) {
    const settings = options || {};
    let response;
    try {
      response = await fetch(url, {
        signal: settings.signal,
        headers: { Accept: "application/json" },
        cache: "no-store",
        credentials: "same-origin",
      });
    } catch (error) {
      if (isAbort(error)) throw error;
      throw new Error(
        "Cannot reach the local dashboard API. Check that the read-only server is running, then retry."
      );
    }
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      if (isAbort(error)) throw error;
      throw new ApiError(
        response.status,
        "invalid_response",
        "The dashboard API returned a response that is not valid JSON."
      );
    }
    if (!response.ok) {
      const info =
        payload && typeof payload === "object" && payload.error && typeof payload.error === "object"
          ? payload.error
          : {};
      const code = typeof info.code === "string" ? info.code : "http_error";
      const message =
        typeof info.message === "string"
          ? info.message
          : "The dashboard API returned HTTP " + response.status + ".";
      throw new ApiError(response.status, code, message, info);
    }
    if (!payload || typeof payload !== "object") {
      throw new ApiError(
        response.status,
        "invalid_response",
        "The dashboard API returned an invalid payload."
      );
    }
    return payload;
  }

  function buildPath(path, params) {
    const query = new URLSearchParams();
    if (params) {
      for (const [key, value] of Object.entries(params)) {
        if (value === null || value === undefined || String(value) === "") continue;
        query.set(key, String(value));
      }
    }
    const text = query.toString();
    return text ? path + "?" + text : path;
  }

  function navigate(path, params) {
    window.history.pushState({}, "", buildPath(path, params));
    window.scrollTo({ top: 0, behavior: "auto" });
    renderRoute();
  }

  function replaceCurrentUrl(path, params) {
    window.history.replaceState({}, "", buildPath(path, params));
    const route = routeForPath(path);
    if (route) updateNav(route, new URLSearchParams(window.location.search));
  }

  function routeForPath(pathname) {
    if (pathname === "/" || pathname === "/overview") return "overview";
    if (pathname === "/sensor-trends") return "sensor-trends";
    if (pathname === "/sessions") return "sessions";
    if (pathname === "/events") return "events";
    if (pathname === "/baselines") return "baselines";
    if (pathname === "/ml") return "ml";
    if (pathname === "/quality") return "quality";
    return null;
  }

  function updateNav(activeRoute, params) {
    const machineId = params ? params.get("machine_id") || "" : "";
    document.querySelectorAll("a[data-nav]").forEach(function (link) {
      const route = link.dataset.route;
      const path = PAGE_PATHS[route] || "/overview";
      link.setAttribute("href", buildPath(path, machineId ? { machine_id: machineId } : null));
      if (route === activeRoute) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });
    document.title = PAGE_TITLES[activeRoute] || "Simulated Data Dashboard";
  }

  function registerPage(route, renderer) {
    pages.set(route, renderer);
  }

  function buildPageHeader(title, subtitle) {
    return el(
      "section",
      { class: "page-heading" },
      el(
        "div",
        { class: "page-heading-copy" },
        el("p", { class: "eyebrow", text: "Phase 5 · Read-only local dashboard" }),
        el("h1", { tabindex: "-1", text: title }),
        el("p", { class: "lede", text: subtitle })
      ),
      el(
        "div",
        { class: "tag-row", "aria-label": "Data status" },
        el("span", { class: "tag tag-warning", text: "SIMULATED DATA" }),
        el("span", { class: "tag tag-outline", text: "Historical records" }),
        el("span", { class: "tag tag-outline", text: "Not live telemetry" })
      )
    );
  }

  function selectControl(id, labelText, options, selectedValue, onChange) {
    const select = el("select", { id: id, name: id, onChange: onChange });
    for (const option of options) {
      const node = el("option", { value: option.value }, option.label);
      if (String(option.value) === String(selectedValue)) node.selected = true;
      select.append(node);
    }
    return el(
      "div",
      { class: "field" },
      el("label", { for: id, text: labelText }),
      select
    );
  }

  function resetLink(href, label) {
    return el(
      "a",
      { class: "button button-secondary", href: href, "data-link": true },
      label || "Reset filters"
    );
  }

  function buildFilterBar(controls, reset) {
    return el(
      "section",
      { class: "panel filter-panel", "aria-label": "Filters" },
      el("div", { class: "filter-grid" }, controls),
      reset ? el("div", { class: "filter-actions" }, reset) : null
    );
  }

  function loadingPanel(message) {
    return el("p", { class: "loading", role: "status" }, message || "Loading historical simulated records…");
  }

  function emptyState(message) {
    return el("p", { class: "empty-state" }, message);
  }

  function notice(kind, title) {
    const body = Array.prototype.slice.call(arguments, 2);
    return el(
      "div",
      { class: "notice notice-" + (kind || "info") },
      title ? el("strong", { text: title }) : null,
      body
    );
  }

  function statCard(label, value, detail) {
    return el(
      "article",
      { class: "stat-card" },
      el("p", { class: "stat-label", text: label }),
      el("p", { class: "stat-value" }, value),
      detail ? el("p", { class: "stat-detail" }, detail) : null
    );
  }

  function definitionList(entries, className) {
    const list = el("dl", { class: className || "detail-list" });
    for (const entry of entries) {
      list.append(el("dt", { text: entry[0] }));
      const valueNode = el("dd");
      appendValue(valueNode, entry[1]);
      list.append(valueNode);
    }
    return list;
  }

  function buildTable(columns, rows, captionText) {
    const table = el("table", { class: "data-table" });
    if (captionText) table.append(el("caption", { text: captionText }));
    const headRow = el("tr");
    for (const column of columns) {
      headRow.append(el("th", { scope: "col", text: column.label }));
    }
    const tbody = el("tbody");
    if (!rows.length) {
      const cell = el("td", { colspan: String(columns.length) }, "No rows match the current view.");
      tbody.append(el("tr", null, cell));
    } else {
      for (const row of rows) {
        const tr = el("tr");
        for (const column of columns) {
          const value =
            typeof column.render === "function" ? column.render(row) : row[column.key];
          const td = el("td");
          appendValue(td, value);
          if (column.numeric) td.className = "numeric";
          tr.append(td);
        }
        tbody.append(tr);
      }
    }
    table.append(el("thead", null, headRow), tbody);
    return el("div", { class: "table-wrap" }, table);
  }

  function buildErrorPanel(error, options) {
    const settings = options || {};
    const isApi = error instanceof ApiError;
    const isMissing = isApi && error.code === "output_unavailable";
    const isFilter =
      isApi &&
      (error.code === "invalid_filter" ||
        error.code === "invalid_query" ||
        error.code === "missing_query");
    let title = "Cannot load dashboard data";
    if (isMissing) {
      title = "Required output files are missing or incomplete";
    } else if (isFilter) {
      title = "This filter is not valid";
    } else if (isApi) {
      title = "The dashboard API returned an error";
    }
    const message =
      error && typeof error.message === "string" && error.message
        ? error.message
        : "An unknown error occurred.";
    const panel = el(
      "section",
      { class: "panel error-panel", role: "alert" },
      el("h2", { text: title }),
      el("p", { class: "error-message", text: message })
    );
    if (isApi) {
      panel.append(el("p", { class: "error-meta", text: "Status " + error.status + " · " + error.code }));
      if (error.group) {
        panel.append(el("p", { class: "error-meta", text: "Data group: " + error.group }));
      }
      if (error.missing.length) {
        panel.append(el("p", { class: "error-meta", text: "Missing files:" }));
        const list = el("ul", { class: "missing-list" });
        for (const name of error.missing) {
          list.append(el("li", null, el("code", { text: name })));
        }
        panel.append(list);
      }
      if (isMissing) {
        panel.append(
          el(
            "p",
            { class: "muted" },
            "Run the completed Phase 1–4 commands, then reload this page. This dashboard only reads existing outputs."
          )
        );
      }
      if (isFilter) {
        panel.append(
          el("p", { class: "muted" }, "Choose a valid value in the filters or reset the filters.")
        );
      }
    } else {
      panel.append(
        el("p", { class: "muted" }, "Check that the local read-only server is running, then try again.")
      );
    }
    const actions = el(
      "div",
      { class: "error-actions" },
      el("button", { type: "button", class: "button", onClick: function () { renderRoute(); } }, "Retry")
    );
    if (settings.resetHref) {
      actions.append(resetLink(settings.resetHref, settings.resetLabel || "Clear filters"));
    }
    panel.append(actions);
    return panel;
  }

  function renderRoute() {
    const route = routeForPath(window.location.pathname);
    const params = new URLSearchParams(window.location.search);
    if (activeController) activeController.abort();
    if (!app) return;
    if (!route || !pages.has(route)) {
      document.title = "Page not found — Simulated Data Dashboard";
      updateNav(null, params);
      app.replaceChildren(
        buildPageHeader("Page not found", "This local dashboard page does not exist."),
        el(
          "p",
          null,
          el("a", { class: "button", href: "/overview", "data-link": true }, "Open Overview")
        )
      );
      return;
    }
    const controller = new AbortController();
    activeController = controller;
    const token = ++renderToken;
    const isCurrent = function () {
      return token === renderToken && !controller.signal.aborted;
    };
    updateNav(route, params);
    Promise.resolve()
      .then(function () {
        return pages.get(route)({ params: params, signal: controller.signal, token: token, isCurrent: isCurrent });
      })
      .catch(function (error) {
        if (isAbort(error) || !isCurrent()) return;
        app.replaceChildren(
          buildPageHeader("Dashboard error", "The page could not be loaded."),
          buildErrorPanel(error)
        );
      });
  }

  document.addEventListener("click", function (event) {
    if (
      event.defaultPrevented ||
      event.button !== 0 ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    ) {
      return;
    }
    const target = event.target instanceof Element ? event.target : null;
    const link = target ? target.closest("a[data-link], a[data-nav]") : null;
    if (!link) return;
    const url = new URL(link.href, window.location.href);
    if (url.origin !== window.location.origin) return;
    event.preventDefault();
    if (url.pathname === window.location.pathname && url.search === window.location.search) {
      renderRoute();
      return;
    }
    window.history.pushState({}, "", url.pathname + url.search);
    window.scrollTo({ top: 0, behavior: "auto" });
    renderRoute();
  });

  window.addEventListener("popstate", function () {
    renderRoute();
  });

  document.addEventListener("DOMContentLoaded", function () {
    renderRoute();
  });

  window.IMIDashboard = {
    app: app,
    SENSOR_KEYS: SENSOR_KEYS,
    SENSOR_LABELS: SENSOR_LABELS,
    METHOD_OPTIONS: METHOD_OPTIONS,
    ApiError: ApiError,
    isAbort: isAbort,
    el: el,
    svgEl: svgEl,
    appendValue: appendValue,
    formatNumber: formatNumber,
    formatScore: formatScore,
    formatPercent: formatPercent,
    formatRate: formatRate,
    formatDuration: formatDuration,
    formatRaw: formatRaw,
    formatList: formatList,
    formatBool: formatBool,
    formatTimestamp: formatTimestamp,
    sensorLabel: sensorLabel,
    fetchJson: fetchJson,
    buildPath: buildPath,
    navigate: navigate,
    replaceCurrentUrl: replaceCurrentUrl,
    registerPage: registerPage,
    renderRoute: renderRoute,
    buildPageHeader: buildPageHeader,
    selectControl: selectControl,
    resetLink: resetLink,
    buildFilterBar: buildFilterBar,
    loadingPanel: loadingPanel,
    emptyState: emptyState,
    notice: notice,
    statCard: statCard,
    definitionList: definitionList,
    buildTable: buildTable,
    buildErrorPanel: buildErrorPanel,
  };
})();
