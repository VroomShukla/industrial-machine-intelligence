(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const app = D.app;
  const ROW_LIMIT = 5000;
  const VIEW_LIMIT = 1000;

  function flagOptions(allowedFlags, selectedFlag) {
    const options = [{ value: "", label: "All unusual flags" }];
    const flags = Array.isArray(allowedFlags) ? allowedFlags : [];
    for (const flag of flags) {
      options.push({ value: String(flag), label: String(flag) });
    }
    if (
      selectedFlag &&
      !options.some(function (option) { return String(option.value) === selectedFlag; })
    ) {
      options.push({ value: selectedFlag, label: selectedFlag + " (unknown flag)" });
    }
    return options;
  }

  function machineOptions(machineIds, selectedMachine) {
    const options = [{ value: "", label: "All machines" }];
    const ids = Array.isArray(machineIds) ? machineIds : [];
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

  function codeCountList(map, emptyText) {
    const entries = map && typeof map === "object" ? Object.entries(map) : [];
    if (!entries.length) return el("p", { class: "muted" }, emptyText);
    const list = el("ul", { class: "plain-list" });
    for (const entry of entries) {
      list.append(
        el("li", null, el("code", { text: entry[0] }), ": " + D.formatNumber(entry[1]))
      );
    }
    return list;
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

  function machineSummaryRows(summary) {
    if (!summary || typeof summary !== "object") return [];
    return Object.entries(summary).map(function (entry) {
      const info = entry[1] && typeof entry[1] === "object" ? entry[1] : {};
      return {
        machine_id: entry[0],
        machine_type: info.machine_type,
        rows: info.rows,
        sessions: info.sessions,
        active_rows: info.active_rows,
        events: info.events,
      };
    });
  }

  function outputGroupRows(groups) {
    if (!groups || typeof groups !== "object") return [];
    return Object.entries(groups).map(function (entry) {
      const info = entry[1] && typeof entry[1] === "object" ? entry[1] : {};
      return {
        name: entry[0],
        available: info.available,
        complete: info.complete,
        missing_files: info.missing_files,
        issues: info.issues,
      };
    });
  }

  function assetRows(assetBlock, kind) {
    const files =
      assetBlock && assetBlock.files && typeof assetBlock.files === "object"
        ? assetBlock.files
        : {};
    return Object.entries(files).map(function (entry) {
      const info = entry[1] && typeof entry[1] === "object" ? entry[1] : {};
      return {
        name: entry[0],
        exists: info.exists === true,
        bytes: info.bytes,
        kind: kind,
      };
    });
  }

  function renderQualityContent(host, payload) {
    const provenance = payload.provenance || {};
    const source = provenance.source || {};
    const validation = payload.validation || {};
    const missing = validation.missing_values || {};
    const duplicates = validation.duplicates || {};
    const notes = payload.notes || {};
    const unusualBlock =
      payload.unusual_records && typeof payload.unusual_records === "object"
        ? payload.unusual_records
        : {};
    const unusualRows = Array.isArray(unusualBlock.rows) ? unusualBlock.rows : [];
    const outputs = payload.outputs || {};
    const groups =
      outputs.groups && typeof outputs.groups === "object" ? outputs.groups : {};
    const groupNames = Object.keys(groups);
    const completeGroups = groupNames.filter(function (name) {
      return groups[name] && groups[name].complete === true;
    }).length;
    const assets = payload.assets || {};
    const figures = assets.figures || {};
    const reports = assets.reports || {};
    const summaryRows = machineSummaryRows(validation.machine_summary);
    const groupRows = outputGroupRows(groups);
    const figureRows = assetRows(figures, "figure");
    const reportRows = assetRows(reports, "report");

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Source rows",
        D.formatNumber(provenance.row_count),
        "Rows in the source dataset"
      ),
      D.statCard(
        "Sessions",
        D.formatNumber(provenance.session_count),
        "Historical recorded sessions"
      ),
      D.statCard(
        "Synthetic events",
        D.formatNumber(provenance.event_count),
        "Synthetic annotations only"
      ),
      D.statCard(
        "Validation warnings",
        D.formatNumber(validation.warning_count),
        validation.is_valid ? "Validation status: valid" : "Validation status: review needed"
      ),
      D.statCard(
        "Unusual-record rows",
        D.formatNumber(unusualBlock.total_rows),
        "Data-quality flags in the current view"
      ),
      D.statCard(
        "Complete output groups",
        D.formatNumber(completeGroups) + " / " + D.formatNumber(groupNames.length),
        "Generated output groups complete"
      )
    );

    const noticePanel = D.notice(
      "warning",
      "Historical simulated data-quality records — not live telemetry",
      el("p", null, D.formatRaw(notes.simulated)),
      el("p", null, D.formatRaw(notes.units)),
      el(
        "p",
        null,
        "Unusual-record flags are data-quality findings in the simulated dataset, not confirmed physical faults or live anomaly detections."
      )
    );

    const provenancePanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Dataset provenance and history" }),
      el(
        "p",
        { class: "muted" },
        "Provenance is read from the processed manifest and existing outputs. The dashboard never edits source or generated files."
      ),
      D.definitionList([
        ["Source path", D.formatRaw(source.path)],
        ["Source rows", D.formatNumber(source.row_count)],
        ["Source file size (bytes)", D.formatNumber(source.size_bytes)],
        ["SHA-256", el("code", { class: "hash", text: D.formatRaw(source.sha256) })],
        ["Pipeline version", D.formatRaw(provenance.pipeline_version)],
        ["Schema version", D.formatRaw(provenance.schema_version)],
        ["Dataset rows", D.formatNumber(provenance.row_count)],
        ["Active rows", D.formatNumber(provenance.active_row_count)],
        ["Synthetic events", D.formatNumber(provenance.event_count)],
        ["Sessions", D.formatNumber(provenance.session_count)],
        ["Machines", D.formatNumber(provenance.machine_count)],
        ["Active definition", D.formatRaw(provenance.active_definition)],
        ["Session key format", D.formatRaw(provenance.session_key_format)],
        ["Data status", D.formatRaw(provenance.data_status)],
      ])
    );

    const summaryColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Machine type",
        render: function (row) { return D.formatRaw(row.machine_type); },
      },
      {
        label: "Rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.rows); },
      },
      {
        label: "Sessions",
        numeric: true,
        render: function (row) { return D.formatNumber(row.sessions); },
      },
      {
        label: "Active rows",
        numeric: true,
        render: function (row) { return D.formatNumber(row.active_rows); },
      },
      {
        label: "Synthetic events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.events); },
      },
    ];
    const validationPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Validation findings" }),
      el("p", { class: "muted" }, "Stored Phase 1 validation results for the simulated dataset."),
      D.definitionList([
        ["Status", validation.is_valid ? "Valid" : "Review needed"],
        ["Rows read", D.formatNumber(validation.rows_read)],
        ["Rows parsed", D.formatNumber(validation.rows_parsed)],
        ["Rows with errors", D.formatNumber(validation.rows_with_errors)],
        ["Errors", D.formatNumber(validation.error_count)],
        ["Warnings", D.formatNumber(validation.warning_count)],
        ["Required empty cells", D.formatNumber(missing.required_empty_cells)],
        ["Missing value tokens", D.formatNumber(missing.missing_value_tokens)],
        ["Exact duplicate rows", D.formatNumber(duplicates.exact_row_count)],
        [
          "Machine-timestamp duplicates",
          D.formatNumber(duplicates.machine_timestamp_count),
        ],
      ]),
      el("p", { class: "unit-note", text: "Validation warnings by code" }),
      codeCountList(validation.warnings_by_code, "No validation warnings recorded."),
      el("p", { class: "unit-note", text: "Validation errors by code" }),
      codeCountList(validation.errors_by_code, "No validation errors recorded."),
      el("h3", { class: "panel-subheading", text: "Machine summary" }),
      D.buildTable(
        summaryColumns,
        summaryRows,
        "Stored Phase 1 validation machine summary — historical simulated data."
      )
    );

    const unusualColumns = [
      { label: "Flag", render: function (row) { return D.formatRaw(row.flag); } },
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      { label: "Session", render: function (row) { return D.formatRaw(row.session_key); } },
      {
        label: "Source line",
        numeric: true,
        render: function (row) { return D.formatNumber(row.source_line); },
      },
      {
        label: "Timestamp (as recorded)",
        render: function (row) { return D.formatTimestamp(row.timestamp); },
      },
      {
        label: "Condition",
        render: function (row) { return D.formatRaw(row.condition_label); },
      },
      {
        label: "Active",
        render: function (row) { return D.formatBool(row.is_active); },
      },
      {
        label: "Active events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.active_event_count); },
      },
      {
        label: "Operating load (units: not documented)",
        numeric: true,
        render: function (row) { return D.formatScore(row.operating_load); },
      },
      {
        label: "Vibration (units: not documented)",
        numeric: true,
        render: function (row) { return D.formatScore(row.vibration); },
      },
    ];
    const unusualPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Unusual-record flags" }),
      el(
        "p",
        { class: "muted" },
        "Data-quality flags from existing Phase 2 outputs. These flags are not confirmed physical faults or live anomaly detections."
      ),
      D.buildTable(
        unusualColumns,
        unusualRows,
        "Unusual-record data-quality flags in historical simulated data — not live telemetry."
      ),
      el(
        "p",
        { class: "table-note" },
        "Operating load and vibration are shown as recorded from the simulated dataset. Sensor units are not documented."
      )
    );
    limitNote(unusualPanel, unusualBlock);

    const groupColumns = [
      { label: "Output group", render: function (row) { return D.formatRaw(row.name); } },
      {
        label: "Available",
        render: function (row) { return D.formatBool(row.available); },
      },
      {
        label: "Complete",
        render: function (row) { return D.formatBool(row.complete); },
      },
      {
        label: "Missing files",
        render: function (row) { return D.formatList(row.missing_files); },
      },
      {
        label: "Issues",
        render: function (row) {
          const issues = Array.isArray(row.issues) ? row.issues : [];
          if (!issues.length) return "—";
          const list = el("ul", { class: "plain-list" });
          for (const issue of issues) {
            const file =
              issue && typeof issue.file === "string" ? issue.file : "unknown file";
            const problem =
              issue && typeof issue.problem === "string"
                ? issue.problem
                : "unknown problem";
            list.append(el("li", null, el("code", { text: file }), ": " + problem));
          }
          return list;
        },
      },
    ];
    const outputsPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Output availability and completeness" }),
      el(
        "p",
        { class: "muted" },
        "Checks the existing generated output files. The dashboard only reads them and never runs the pipeline."
      ),
      D.definitionList([
        ["All groups available", D.formatBool(outputs.all_available)],
        ["All groups complete", D.formatBool(outputs.all_complete)],
        ["Available groups", D.formatList(outputs.available_groups)],
        ["Missing groups", D.formatList(outputs.missing_groups)],
        ["Incomplete groups", D.formatList(outputs.incomplete_groups)],
        [
          "Row limits",
          outputs.row_limits && typeof outputs.row_limits === "object"
            ? "Default " +
              D.formatNumber(outputs.row_limits.default) +
              " · max " +
              D.formatNumber(outputs.row_limits.max)
            : "—",
        ],
      ]),
      D.buildTable(
        groupColumns,
        groupRows,
        "Existing generated output groups — availability and format checks only."
      )
    );

    function assetColumns(kind) {
      return [
        {
          label: "Approved file",
          render: function (row) {
            if (row.exists) {
              return el(
                "a",
                {
                  href:
                    (kind === "figure" ? "/assets/figures/" : "/assets/reports/") +
                    encodeURIComponent(row.name),
                },
                row.name
              );
            }
            return D.formatRaw(row.name);
          },
        },
        {
          label: "Available",
          render: function (row) { return D.formatBool(row.exists); },
        },
        {
          label: "Size (bytes)",
          numeric: true,
          render: function (row) { return D.formatNumber(row.bytes); },
        },
      ];
    }
    const assetsPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Approved figures and reports" }),
      el(
        "p",
        { class: "muted" },
        "Only explicitly approved figure and report files are listed and served by the local dashboard. Missing approved files are shown but not linked."
      ),
      el("h3", { class: "panel-subheading", text: "Approved figures" }),
      D.buildTable(
        assetColumns("figure"),
        figureRows,
        "Approved figure files from reports/figures — historical simulated data."
      ),
      el("h3", { class: "panel-subheading", text: "Approved reports" }),
      D.buildTable(
        assetColumns("report"),
        reportRows,
        "Approved report files from reports — historical simulated data."
      )
    );

    host.replaceChildren(
      noticePanel,
      stats,
      provenancePanel,
      validationPanel,
      unusualPanel,
      outputsPanel,
      assetsPanel
    );
  }

  async function renderQuality(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const header = D.buildPageHeader(
      "History / Data Quality",
      "Dataset history, provenance, validation findings, unusual-record flags, and output availability. Historical simulated data, not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/quality?limit=" + ROW_LIMIT, { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/quality" }));
      return;
    }
    if (!isCurrent()) return;

    const requestedFlag = params.get("flag") || "";
    const requestedMachine = params.get("machine_id") || "";
    const summary =
      catalog.validation && typeof catalog.validation.machine_summary === "object"
        ? catalog.validation.machine_summary
        : {};
    const machineIds = Object.keys(summary)
      .filter(function (key) { return Boolean(key); })
      .sort();
    const hasExplicitFilter = Boolean(requestedFlag || requestedMachine);
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "quality-flag",
          "Unusual flag",
          flagOptions(catalog.allowed_unusual_flags, requestedFlag),
          requestedFlag,
          function (event) {
            D.navigate("/quality", {
              flag: event.target.value,
              machine_id: requestedMachine,
            });
          }
        ),
        D.selectControl(
          "quality-machine",
          "Machine",
          machineOptions(machineIds, requestedMachine),
          requestedMachine,
          function (event) {
            D.navigate("/quality", {
              flag: requestedFlag,
              machine_id: event.target.value,
            });
          }
        ),
      ],
      hasExplicitFilter ? D.resetLink("/quality") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!hasExplicitFilter) {
      renderQualityContent(contentHost, catalog);
      return;
    }

    contentHost.append(D.loadingPanel("Loading filtered historical simulated data-quality records…"));
    const query = new URLSearchParams();
    query.set("limit", String(VIEW_LIMIT));
    if (requestedFlag) query.set("flag", requestedFlag);
    if (requestedMachine) query.set("machine_id", requestedMachine);
    let filtered;
    try {
      filtered = await D.fetchJson("/api/quality?" + query.toString(), { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(D.buildErrorPanel(error, { resetHref: "/quality" }));
      return;
    }
    if (!isCurrent()) return;
    renderQualityContent(contentHost, filtered);
  }

  D.registerPage("quality", renderQuality);
})();
