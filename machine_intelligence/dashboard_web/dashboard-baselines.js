(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const app = D.app;
  const ROW_LIMIT = 5000;
  const VIEW_LIMIT = 1000;

  function tableBlock(payload, name) {
    const tables =
      payload && payload.tables && typeof payload.tables === "object" ? payload.tables : {};
    const block = tables[name] && typeof tables[name] === "object" ? tables[name] : {};
    return {
      block: block,
      rows: Array.isArray(block.rows) ? block.rows : [],
    };
  }

  function methodLabel(labels, method) {
    if (labels && typeof labels === "object" && typeof labels[method] === "string") {
      return labels[method];
    }
    return D.formatRaw(method);
  }

  function methodSummary(methods) {
    if (!Array.isArray(methods)) return "—";
    const labels = methods
      .map(function (method) {
        if (typeof method === "string") return method;
        if (method && typeof method === "object") return method.label || method.name || "";
        return "";
      })
      .filter(Boolean);
    return labels.length ? labels.join(", ") : "—";
  }

  function sameNumber(left, right) {
    const a = Number(left);
    const b = Number(right);
    return Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) < 1e-9;
  }

  function budgetSetup(catalog, selectedBudget) {
    const rates = Array.isArray(catalog.allowed_train_alarm_rates)
      ? catalog.allowed_train_alarm_rates
      : [];
    const primary =
      catalog.dataset && typeof catalog.dataset === "object"
        ? catalog.dataset.primary_train_alarm_rate
        : null;
    const defaultRate = rates.find(function (rate) {
      return sameNumber(rate, primary);
    });
    const matched = selectedBudget
      ? rates.find(function (rate) { return sameNumber(rate, selectedBudget); })
      : undefined;
    const options = rates.map(function (rate) {
      return {
        value: String(rate),
        label:
          D.formatRate(rate) + (sameNumber(rate, primary) ? " (primary)" : ""),
      };
    });
    if (selectedBudget && matched === undefined) {
      options.push({ value: selectedBudget, label: selectedBudget + " (invalid budget)" });
    }
    let selectedValue = "";
    if (selectedBudget) {
      selectedValue = matched === undefined ? selectedBudget : String(matched);
    } else if (defaultRate !== undefined) {
      selectedValue = String(defaultRate);
    } else if (rates.length) {
      selectedValue = String(rates[0]);
    }
    return { options: options, selectedValue: selectedValue };
  }

  function methodOptions(allowedMethods, labels, selectedMethod) {
    const options = [{ value: "", label: "All Phase 3 methods" }];
    const methods = Array.isArray(allowedMethods) ? allowedMethods : [];
    for (const method of methods) {
      options.push({ value: String(method), label: methodLabel(labels, method) });
    }
    if (
      selectedMethod &&
      !options.some(function (option) { return String(option.value) === selectedMethod; })
    ) {
      options.push({ value: selectedMethod, label: selectedMethod + " (unknown method)" });
    }
    return options;
  }

  function machineOptions(machines, selectedMachine) {
    const options = [{ value: "", label: "All machines" }];
    const ids = Array.isArray(machines) ? machines : [];
    for (const machineId of ids) {
      options.push({ value: String(machineId), label: D.formatRaw(machineId) });
    }
    if (
      selectedMachine &&
      !options.some(function (option) { return String(option.value) === selectedMachine; })
    ) {
      options.push({
        value: selectedMachine,
        label: selectedMachine + " (not in available data)",
      });
    }
    return options;
  }

  function limitNote(section, block) {
    if (block && block.truncated) {
      section.append(
        el(
          "p",
          { class: "table-note" },
          "Showing the first " +
            D.formatNumber(block.returned_rows) +
            " of " +
            D.formatNumber(block.total_rows) +
            " rows (limit " +
            D.formatNumber(block.limit) +
            ")."
        )
      );
    }
  }

  function caveatList(caveats) {
    const items = Array.isArray(caveats)
      ? caveats.filter(function (item) { return typeof item === "string" && item; })
      : [];
    if (!items.length) return el("p", { class: "muted" }, "No caveats recorded.");
    const list = el("ul", { class: "plain-list" });
    for (const item of items) list.append(el("li", null, item));
    return list;
  }

  function tablePanel(title, description, columns, block, caption, extraNote) {
    const section = el("section", { class: "panel" }, el("h2", { text: title }));
    if (description) section.append(el("p", { class: "muted" }, description));
    section.append(
      D.buildTable(
        columns,
        Array.isArray(block.rows) ? block.rows : [],
        caption
      )
    );
    if (extraNote) section.append(el("p", { class: "table-note" }, extraNote));
    limitNote(section, block);
    return section;
  }

  function flagBadge(value) {
    return el(
      "span",
      { class: value === true ? "flag-yes" : "flag-no" },
      D.formatBool(value)
    );
  }

  function renderBaselinesContent(host, payload) {
    const dataset = payload.dataset || {};
    const notes = payload.notes || {};
    const labels = payload.method_labels || {};
    const metrics = tableBlock(payload, "metrics");
    const thresholds = tableBlock(payload, "thresholds");
    const sensitivity = tableBlock(payload, "threshold_sensitivity");
    const perEvent = tableBlock(payload, "per_event_detection");
    const episodes = tableBlock(payload, "false_positive_episodes");
    const diagnostics = tableBlock(payload, "training_flag_diagnostic");
    const sensorFlags = tableBlock(payload, "sensor_flag_counts");
    const allowedRates = Array.isArray(payload.allowed_train_alarm_rates)
      ? payload.allowed_train_alarm_rates
      : [];

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Training rows",
        D.formatNumber(dataset.training_row_count),
        "Used to fit models and thresholds in stored Phase 3 outputs"
      ),
      D.statCard(
        "Evaluation rows",
        D.formatNumber(dataset.evaluation_row_count),
        "Held-out evaluation sessions only"
      ),
      D.statCard(
        "Primary training budget",
        D.formatRate(dataset.primary_train_alarm_rate),
        "Stored primary training alarm budget"
      ),
      D.statCard(
        "Metric rows in view",
        D.formatNumber(metrics.block.total_rows),
        "Stored evaluation rows for the current filters"
      )
    );

    const noticePanel = D.notice(
      "warning",
      "Historical simulated baseline evaluation — not live telemetry",
      el(
        "p",
        null,
        "All values come from the simulated dataset. Stored Phase 3 thresholds, metrics, and flags are displayed as-is; the dashboard does not recalculate scores or thresholds."
      ),
      el("p", null, D.formatRaw(notes.labels))
    );

    const contextPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Phase 3 methods, split, and dataset" }),
      D.definitionList([
        ["Methods", methodSummary(payload.methods)],
        ["Split rule", D.formatRaw(payload.split_rule)],
        ["Machine IDs", D.formatList(dataset.machine_ids)],
        [
          "Training / evaluation rows",
          D.formatNumber(dataset.training_row_count) +
            " / " +
            D.formatNumber(dataset.evaluation_row_count),
        ],
        [
          "Training session fraction",
          D.formatNumber(dataset.train_session_fraction, 3),
        ],
        [
          "Primary training alarm budget",
          D.formatRate(dataset.primary_train_alarm_rate),
        ],
        [
          "Sensitivity training alarm budgets",
          allowedRates.length
            ? allowedRates
                .map(function (rate) { return D.formatRate(rate); })
                .join(", ")
            : "—",
        ],
        ["Metrics source", D.formatRaw(payload.metrics_source)],
        ["Budget note", D.formatRaw(notes.budget)],
        ["Per-event note", D.formatRaw(notes.per_event)],
        ["Label note", D.formatRaw(notes.labels)],
      ]),
      el("h3", { class: "panel-subheading", text: "Phase 3 caveats" }),
      caveatList(payload.caveats)
    );

    const metricColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      {
        label: "Budget",
        numeric: true,
        render: function (row) { return D.formatRate(row.train_alarm_rate); },
      },
      {
        label: "Threshold",
        numeric: true,
        render: function (row) { return D.formatScore(row.threshold); },
      },
      {
        label: "Flagged rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_record_count); },
      },
      {
        label: "Precision",
        numeric: true,
        render: function (row) { return D.formatNumber(row.precision, 3); },
      },
      {
        label: "Recall",
        numeric: true,
        render: function (row) { return D.formatNumber(row.recall, 3); },
      },
      {
        label: "F1",
        numeric: true,
        render: function (row) { return D.formatNumber(row.f1_score, 3); },
      },
      {
        label: "False positive rate",
        numeric: true,
        render: function (row) { return D.formatRate(row.false_positive_rate); },
      },
      {
        label: "Detected events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.detected_events); },
      },
      {
        label: "Missed events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.missed_events); },
      },
      {
        label: "Event recall",
        numeric: true,
        render: function (row) { return D.formatNumber(row.event_recall, 3); },
      },
      {
        label: "False positive episodes",
        numeric: true,
        render: function (row) { return D.formatNumber(row.false_positive_episodes); },
      },
      {
        label: "Median latency",
        numeric: true,
        render: function (row) { return D.formatDuration(row.latency_median_seconds); },
      },
    ];
    const metricsPanel = tablePanel(
      "Evaluation metrics",
      "Metrics rows use the requested training alarm budget. Source: " +
        D.formatRaw(payload.metrics_source) +
        ". The dashboard does not recompute precision, recall, or related metrics.",
      metricColumns,
      metrics.block,
      "Stored Phase 3 evaluation metrics — historical simulated data, not live telemetry.",
      notes.budget
    );

    const thresholdColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      {
        label: "Budget",
        numeric: true,
        render: function (row) { return D.formatRate(row.train_alarm_rate); },
      },
      {
        label: "Score quantile",
        numeric: true,
        render: function (row) { return D.formatNumber(row.score_quantile, 4); },
      },
      {
        label: "Threshold",
        numeric: true,
        render: function (row) { return D.formatScore(row.threshold); },
      },
      {
        label: "Training rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.training_rows); },
      },
      {
        label: "Training flagged rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.training_flagged_rows); },
      },
      {
        label: "Training flagged %",
        numeric: true,
        render: function (row) {
          return D.formatPercent(row.training_flagged_percentage);
        },
      },
    ];
    const thresholdsPanel = tablePanel(
      "Stored thresholds",
      "Stored primary-budget thresholds from baseline_thresholds.csv. This table does not change with the requested training alarm budget.",
      thresholdColumns,
      thresholds.block,
      "Stored Phase 3 thresholds — historical simulated data, not live telemetry."
    );

    const sensitivityColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      {
        label: "Budget",
        numeric: true,
        render: function (row) { return D.formatRate(row.train_alarm_rate); },
      },
      {
        label: "Threshold",
        numeric: true,
        render: function (row) { return D.formatScore(row.threshold); },
      },
      {
        label: "Flagged rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_record_count); },
      },
      {
        label: "Precision",
        numeric: true,
        render: function (row) { return D.formatNumber(row.precision, 3); },
      },
      {
        label: "Recall",
        numeric: true,
        render: function (row) { return D.formatNumber(row.recall, 3); },
      },
      {
        label: "F1",
        numeric: true,
        render: function (row) { return D.formatNumber(row.f1_score, 3); },
      },
      {
        label: "False positive rate",
        numeric: true,
        render: function (row) { return D.formatRate(row.false_positive_rate); },
      },
      {
        label: "Detected events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.detected_events); },
      },
      {
        label: "Event recall",
        numeric: true,
        render: function (row) { return D.formatNumber(row.event_recall, 3); },
      },
      {
        label: "False positive episodes",
        numeric: true,
        render: function (row) { return D.formatNumber(row.false_positive_episodes); },
      },
    ];
    const sensitivityPanel = tablePanel(
      "Threshold sensitivity",
      "Stored Phase 3 metrics for every available training alarm budget.",
      sensitivityColumns,
      sensitivity.block,
      "Stored Phase 3 threshold sensitivity — historical simulated data, not live telemetry."
    );

    const eventColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      { label: "Event ID", render: function (row) { return D.formatRaw(row.event_id); } },
      {
        label: "Fault type (synthetic)",
        render: function (row) { return D.formatRaw(row.fault_type); },
      },
      { label: "Session", render: function (row) { return D.formatRaw(row.session_key); } },
      {
        label: "Start (as recorded)",
        render: function (row) { return D.formatTimestamp(row.start_timestamp); },
      },
      {
        label: "End (as recorded)",
        render: function (row) { return D.formatTimestamp(row.end_timestamp); },
      },
      {
        label: "Samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.sample_count); },
      },
      {
        label: "Detected",
        render: function (row) { return flagBadge(row.detected); },
      },
      {
        label: "Flagged event samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_event_samples); },
      },
      {
        label: "Flagged event sample %",
        numeric: true,
        render: function (row) {
          return D.formatPercent(row.flagged_event_sample_percentage);
        },
      },
      {
        label: "Detection latency",
        numeric: true,
        render: function (row) { return D.formatDuration(row.detection_latency_seconds); },
      },
    ];
    const perEventPanel = tablePanel(
      "Per-event detection",
      "Per-event detection rows are stored for the primary 5% budget only. Event IDs and fault types are synthetic annotations used for evaluation only, not confirmed physical faults.",
      eventColumns,
      perEvent.block,
      "Stored Phase 3 per-event detection — synthetic evaluation labels only.",
      notes.per_event
    );

    const episodeColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      { label: "Session", render: function (row) { return D.formatRaw(row.session_key); } },
      {
        label: "Start (as recorded)",
        render: function (row) { return D.formatTimestamp(row.start_timestamp); },
      },
      {
        label: "End (as recorded)",
        render: function (row) { return D.formatTimestamp(row.end_timestamp); },
      },
      {
        label: "Rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.row_count); },
      },
      {
        label: "Duration",
        numeric: true,
        render: function (row) { return D.formatDuration(row.duration_seconds); },
      },
    ];
    const episodesPanel = tablePanel(
      "False-positive episodes",
      "Stored Phase 3 false-positive episodes for the selected view.",
      episodeColumns,
      episodes.block,
      "Stored Phase 3 false-positive episodes — historical simulated data, not live telemetry."
    );

    const diagnosticColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      {
        label: "Budget",
        numeric: true,
        render: function (row) { return D.formatRate(row.train_alarm_rate); },
      },
      {
        label: "Threshold",
        numeric: true,
        render: function (row) { return D.formatScore(row.threshold); },
      },
      {
        label: "Training rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.training_rows); },
      },
      {
        label: "Flagged training rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_training_rows); },
      },
      {
        label: "Flagged training %",
        numeric: true,
        render: function (row) {
          return D.formatPercent(row.flagged_training_percentage);
        },
      },
    ];
    const diagnosticsPanel = tablePanel(
      "Training flag diagnostic",
      "Post-fitting diagnostic of training rows flagged at the stored threshold. Synthetic labels never enter fitting or threshold selection; this table is diagnostic only.",
      diagnosticColumns,
      diagnostics.block,
      "Stored Phase 3 training-flag diagnostic — historical simulated data."
    );

    const sensorColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      {
        label: "Sensor",
        render: function (row) { return D.sensorLabel(row.sensor); },
      },
      {
        label: "Flagged active rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_active_rows); },
      },
      {
        label: "Flagged non-active rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_non_active_rows); },
      },
      {
        label: "Flagged total rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.flagged_total_rows); },
      },
    ];
    const sensorPanel = tablePanel(
      "Sensor flag counts",
      "Stored Phase 3 flagged-row counts by sensor. Sensor units are not documented. Counts are not recomputed in the dashboard.",
      sensorColumns,
      sensorFlags.block,
      "Stored Phase 3 sensor flag counts — historical simulated data."
    );

    host.replaceChildren(
      noticePanel,
      stats,
      contextPanel,
      metricsPanel,
      thresholdsPanel,
      sensitivityPanel,
      perEventPanel,
      episodesPanel,
      diagnosticsPanel,
      sensorPanel
    );
  }

  async function renderBaselines(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const header = D.buildPageHeader(
      "Statistical Baselines",
      "Stored Phase 3 methods, thresholds, evaluation results, and sensitivity comparisons. Historical simulated data, not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/baselines?limit=" + ROW_LIMIT, { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/baselines" }));
      return;
    }
    if (!isCurrent()) return;

    const requestedMachine = params.get("machine_id") || "";
    const requestedMethod = params.get("method") || "";
    const requestedBudget = params.get("train_alarm_rate") || "";
    const machines =
      catalog.dataset && Array.isArray(catalog.dataset.machine_ids)
        ? catalog.dataset.machine_ids
        : [];
    const labels = catalog.method_labels || {};
    const budget = budgetSetup(catalog, requestedBudget);

    const hasExplicitFilter = Boolean(
      requestedMachine || requestedMethod || requestedBudget
    );
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "baselines-machine",
          "Machine",
          machineOptions(machines, requestedMachine),
          requestedMachine,
          function (event) {
            D.navigate("/baselines", {
              machine_id: event.target.value,
              method: requestedMethod,
              train_alarm_rate: requestedBudget,
            });
          }
        ),
        D.selectControl(
          "baselines-method",
          "Method",
          methodOptions(catalog.allowed_methods, labels, requestedMethod),
          requestedMethod,
          function (event) {
            D.navigate("/baselines", {
              machine_id: requestedMachine,
              method: event.target.value,
              train_alarm_rate: requestedBudget,
            });
          }
        ),
        D.selectControl(
          "baselines-budget",
          "Training alarm budget",
          budget.options,
          budget.selectedValue,
          function (event) {
            D.navigate("/baselines", {
              machine_id: requestedMachine,
              method: requestedMethod,
              train_alarm_rate: event.target.value,
            });
          }
        ),
      ],
      hasExplicitFilter ? D.resetLink("/baselines") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!hasExplicitFilter) {
      renderBaselinesContent(contentHost, catalog);
      return;
    }

    contentHost.append(D.loadingPanel("Loading filtered historical simulated baseline results…"));
    const query = new URLSearchParams();
    query.set("limit", String(VIEW_LIMIT));
    if (requestedMachine) query.set("machine_id", requestedMachine);
    if (requestedMethod) query.set("method", requestedMethod);
    if (requestedBudget) query.set("train_alarm_rate", requestedBudget);
    let filtered;
    try {
      filtered = await D.fetchJson("/api/baselines?" + query.toString(), { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(D.buildErrorPanel(error, { resetHref: "/baselines" }));
      return;
    }
    if (!isCurrent()) return;
    renderBaselinesContent(contentHost, filtered);
  }

  D.registerPage("baselines", renderBaselines);
})();
