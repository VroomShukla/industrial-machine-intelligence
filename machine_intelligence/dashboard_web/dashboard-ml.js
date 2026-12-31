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

  function methodOptions(catalog, selectedMethod) {
    const options = [
      { value: "", label: "All methods (Phase 3 references and Phase 4 ML)" },
    ];
    const allowed = Array.isArray(catalog.allowed_methods) ? catalog.allowed_methods : [];
    const phase4 = Array.isArray(catalog.phase4_methods) ? catalog.phase4_methods : [];
    const labels = catalog.method_labels || {};
    for (const method of allowed) {
      const suffix =
        phase4.indexOf(method) >= 0 ? " (Phase 4 ML)" : " (Phase 3 reference)";
      options.push({
        value: String(method),
        label: methodLabel(labels, method) + suffix,
      });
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
      D.buildTable(columns, Array.isArray(block.rows) ? block.rows : [], caption)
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

  function sourcePhaseLabel(value) {
    if (value === 3) return "Phase 3 reference";
    if (value === 4) return "Phase 4 ML";
    return D.formatRaw(value);
  }

  function sourcePhaseBadge(value) {
    return el(
      "span",
      { class: "split-badge", text: sourcePhaseLabel(value) }
    );
  }

  function renderMlContent(host, payload) {
    const dataset = payload.dataset || {};
    const notes = payload.notes || {};
    const labels = payload.method_labels || {};
    const improvement = payload.improvement || {};
    const checks = improvement.checks && typeof improvement.checks === "object"
      ? improvement.checks
      : { rows: [] };
    const metrics = tableBlock(payload, "metrics");
    const thresholds = tableBlock(payload, "thresholds");
    const sensitivity = tableBlock(payload, "threshold_sensitivity");
    const perEvent = tableBlock(payload, "per_event_detection");
    const episodes = tableBlock(payload, "false_positive_episodes");
    const diagnostics = tableBlock(payload, "training_flag_diagnostic");
    const pca = tableBlock(payload, "pca_components");
    const scaling = tableBlock(payload, "scaling");
    const allowedRates = Array.isArray(payload.allowed_train_alarm_rates)
      ? payload.allowed_train_alarm_rates
      : [];
    const methodFilter =
      payload.filters && typeof payload.filters.method === "string"
        ? payload.filters.method
        : "";

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Training rows",
        D.formatNumber(dataset.training_row_count),
        "Used to fit models and scaling in stored Phase 4 outputs"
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
        "Feature count",
        D.formatNumber(dataset.feature_count),
        "Fixed Phase 4 feature design"
      ),
      D.statCard(
        "Strict improvements",
        D.formatNumber(improvement.strict_improvement_count) +
          " of " +
          D.formatNumber(improvement.total_checks) +
          " checks",
        "Against Phase 3 reference methods"
      )
    );

    const noticePanel = D.notice(
      "warning",
      "Historical simulated ML and comparison results — not live telemetry",
      el(
        "p",
        null,
        "All values come from the simulated dataset. Stored Phase 4 outputs and Phase 3 reference outputs are displayed as-is; the dashboard does not recompute models, scores, or thresholds."
      ),
      el("p", null, D.formatRaw(notes.labels))
    );

    const improvementColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "ML method",
        render: function (row) { return methodLabel(labels, row.ml_method); },
      },
      {
        label: "Phase 3 reference",
        render: function (row) { return methodLabel(labels, row.phase3_method); },
      },
      {
        label: "Strict improvement",
        render: function (row) { return flagBadge(row.strict_improvement); },
      },
    ];
    const improvementPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Phase 4 improvement checks" }),
      el(
        "p",
        { class: "muted" },
        "Improvement rule: " +
          D.formatRaw(improvement.rule) +
          " Counts reflect the current filters."
      ),
      el(
        "p",
        null,
        "Strict improvements: " +
          D.formatNumber(improvement.strict_improvement_count) +
          " of " +
          D.formatNumber(improvement.total_checks) +
          " checks."
      ),
      D.buildTable(
        improvementColumns,
        Array.isArray(checks.rows) ? checks.rows : [],
        "Stored Phase 4 improvement checks — historical simulated data, not live telemetry."
      )
    );
    limitNote(improvementPanel, checks);

    const contextPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Phase 4 methods, dataset, and caveats" }),
      D.definitionList([
        ["Phase 4 methods", methodSummary(payload.methods)],
        ["Phase 3 reference methods", methodSummary(payload.phase3_reference)],
        ["Machine IDs", D.formatList(dataset.machine_ids)],
        [
          "Training / evaluation rows",
          D.formatNumber(dataset.training_row_count) +
            " / " +
            D.formatNumber(dataset.evaluation_row_count),
        ],
        ["Feature count", D.formatNumber(dataset.feature_count)],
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
      el("h3", { class: "panel-subheading", text: "Phase 4 caveats" }),
      caveatList(payload.caveats)
    );

    const metricColumns = [
      {
        label: "Source phase",
        render: function (row) { return sourcePhaseBadge(row.source_phase); },
      },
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
      "Model comparison metrics",
      "Compares Phase 3 reference methods and Phase 4 ML methods using stored comparison outputs. Source: " +
        D.formatRaw(payload.metrics_source) +
        ". Metrics use the requested training alarm budget. The dashboard does not recompute model results.",
      metricColumns,
      metrics.block,
      "Stored Phase 4 comparison metrics — historical simulated data, not live telemetry.",
      notes.budget
    );

    const thresholdColumns = [
      {
        label: "Source phase",
        render: function (row) { return sourcePhaseBadge(row.source_phase); },
      },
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
      "Comparison thresholds",
      "Stored primary-budget thresholds from comparison_thresholds.csv. This table does not change with the requested training alarm budget.",
      thresholdColumns,
      thresholds.block,
      "Stored Phase 4 comparison thresholds — historical simulated data, not live telemetry."
    );

    const sensitivityColumns = [
      {
        label: "Source phase",
        render: function (row) { return sourcePhaseBadge(row.source_phase); },
      },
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
      "Comparison threshold sensitivity",
      "Stored comparison metrics for every available training alarm budget.",
      sensitivityColumns,
      sensitivity.block,
      "Stored Phase 4 comparison threshold sensitivity — historical simulated data, not live telemetry."
    );

    const eventColumns = [
      {
        label: "Source phase",
        render: function (row) { return sourcePhaseBadge(row.source_phase); },
      },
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
      "Per-event detection comparison",
      "Per-event detection rows are stored for the primary 5% budget only. Event IDs and fault types are synthetic annotations used for evaluation only, not confirmed physical faults.",
      eventColumns,
      perEvent.block,
      "Stored Phase 4 per-event detection comparison — synthetic evaluation labels only.",
      notes.per_event
    );

    const episodeColumns = [
      {
        label: "Method",
        render: function (row) { return methodLabel(labels, row.method); },
      },
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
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
      "ML false-positive episodes",
      "Stored Phase 4 ML false-positive episodes for the selected view.",
      episodeColumns,
      episodes.block,
      "Stored Phase 4 false-positive episodes — historical simulated data, not live telemetry."
    );

    const diagnosticColumns = [
      {
        label: "Source phase",
        render: function (row) { return sourcePhaseBadge(row.source_phase); },
      },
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
      "ML training flag diagnostic",
      "Post-fitting diagnostic of ML training rows flagged at the stored threshold. Synthetic labels never enter fitting or threshold selection; this table is diagnostic only.",
      diagnosticColumns,
      diagnostics.block,
      "Stored Phase 4 training-flag diagnostic — historical simulated data."
    );

    const panels = [
      noticePanel,
      stats,
      improvementPanel,
      contextPanel,
      metricsPanel,
      thresholdsPanel,
      sensitivityPanel,
      perEventPanel,
      episodesPanel,
      diagnosticsPanel,
    ];

    if (!methodFilter || methodFilter === "pca_reconstruction") {
      const pcaColumns = [
        { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
        {
          label: "Component",
          numeric: true,
          render: function (row) { return D.formatNumber(row.component); },
        },
        {
          label: "Retained",
          render: function (row) { return D.formatBool(row.retained); },
        },
        {
          label: "Explained variance ratio",
          numeric: true,
          render: function (row) { return D.formatScore(row.explained_variance_ratio); },
        },
        {
          label: "Cumulative explained variance ratio",
          numeric: true,
          render: function (row) {
            return D.formatScore(row.cumulative_explained_variance_ratio);
          },
        },
      ];
      for (const sensor of D.SENSOR_KEYS) {
        pcaColumns.push({
          label: "Loading: " + D.sensorLabel(sensor),
          numeric: true,
          render: (function (key) {
            return function (row) { return D.formatScore(row[key]); };
          })(sensor),
        });
      }
      for (const sensor of D.SENSOR_KEYS) {
        pcaColumns.push({
          label: "Loading: local " + D.sensorLabel(sensor),
          numeric: true,
          render: (function (key) {
            return function (row) { return D.formatScore(row[key]); };
          })("local_" + sensor),
        });
      }
      panels.push(
        tablePanel(
          "PCA components",
          "Stored Phase 4 PCA components, explained-variance ratios, and feature loadings for the 10 fixed features. Values are displayed as-is.",
          pcaColumns,
          pca.block,
          "Stored Phase 4 PCA results — historical simulated data, not live telemetry."
        )
      );
    }

    if (scaling.rows.length) {
      const scalingColumns = [
        { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
        { label: "Feature", render: function (row) { return D.formatRaw(row.feature); } },
        { label: "Block", render: function (row) { return D.formatRaw(row.block); } },
        {
          label: "Location",
          numeric: true,
          render: function (row) { return D.formatScore(row.location); },
        },
        {
          label: "Scale",
          numeric: true,
          render: function (row) { return D.formatScore(row.scale); },
        },
        {
          label: "Scale type",
          render: function (row) { return D.formatRaw(row.scale_type); },
        },
      ];
      panels.push(
        tablePanel(
          "Feature scaling parameters",
          "Stored training feature scaling parameters from ml_scaling.csv. Feature values are not recalculated in the dashboard.",
          scalingColumns,
          scaling.block,
          "Stored Phase 4 feature scaling parameters — historical simulated data."
        )
      );
    }

    host.replaceChildren(...panels);
  }

  async function renderMl(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const header = D.buildPageHeader(
      "ML / Comparisons",
      "Stored Phase 4 model results and comparisons against Phase 3 statistical baselines. Historical simulated data, not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/ml?limit=" + ROW_LIMIT, { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/ml" }));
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
    const budget = budgetSetup(catalog, requestedBudget);

    const hasExplicitFilter = Boolean(
      requestedMachine || requestedMethod || requestedBudget
    );
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "ml-machine",
          "Machine",
          machineOptions(machines, requestedMachine),
          requestedMachine,
          function (event) {
            D.navigate("/ml", {
              machine_id: event.target.value,
              method: requestedMethod,
              train_alarm_rate: requestedBudget,
            });
          }
        ),
        D.selectControl(
          "ml-method",
          "Method",
          methodOptions(catalog, requestedMethod),
          requestedMethod,
          function (event) {
            D.navigate("/ml", {
              machine_id: requestedMachine,
              method: event.target.value,
              train_alarm_rate: requestedBudget,
            });
          }
        ),
        D.selectControl(
          "ml-budget",
          "Training alarm budget",
          budget.options,
          budget.selectedValue,
          function (event) {
            D.navigate("/ml", {
              machine_id: requestedMachine,
              method: requestedMethod,
              train_alarm_rate: event.target.value,
            });
          }
        ),
      ],
      hasExplicitFilter ? D.resetLink("/ml") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!hasExplicitFilter) {
      renderMlContent(contentHost, catalog);
      return;
    }

    contentHost.append(D.loadingPanel("Loading filtered historical simulated ML results…"));
    const query = new URLSearchParams();
    query.set("limit", String(VIEW_LIMIT));
    if (requestedMachine) query.set("machine_id", requestedMachine);
    if (requestedMethod) query.set("method", requestedMethod);
    if (requestedBudget) query.set("train_alarm_rate", requestedBudget);
    let filtered;
    try {
      filtered = await D.fetchJson("/api/ml?" + query.toString(), { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(D.buildErrorPanel(error, { resetHref: "/ml" }));
      return;
    }
    if (!isCurrent()) return;
    renderMlContent(contentHost, filtered);
  }

  D.registerPage("ml", renderMl);
})();
