(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const svgEl = D.svgEl;
  const app = D.app;
  const MAX_SAMPLE_ROWS = 50;

  function methodSelectOptions(selectedMethod) {
    const options = D.METHOD_OPTIONS.map(function (option) {
      return { value: option.value, label: option.label };
    });
    if (
      selectedMethod &&
      !options.some(function (option) { return option.value === selectedMethod; })
    ) {
      options.push({
        value: selectedMethod,
        label: selectedMethod + " (unknown method)",
      });
    }
    return options;
  }

  function buildChart(sensor, label, rows) {
    const values = rows.map(function (row) { return Number(row[sensor]); });
    if (!values.length || !values.every(Number.isFinite)) {
      return el("p", { class: "empty-state" }, "No numeric values are available for this sensor.");
    }
    const width = 640;
    const height = 200;
    const left = 58;
    const right = 14;
    const top = 14;
    const bottom = 30;
    const innerWidth = width - left - right;
    const innerHeight = height - top - bottom;
    const min = Math.min.apply(null, values);
    const max = Math.max.apply(null, values);
    const pad = min === max ? Math.abs(min) * 0.05 || 1 : (max - min) * 0.08;
    const yMin = min - pad;
    const yMax = max + pad;
    function x(index) {
      return left + (values.length === 1 ? innerWidth / 2 : (index / (values.length - 1)) * innerWidth);
    }
    function y(value) {
      return top + (1 - (value - yMin) / (yMax - yMin)) * innerHeight;
    }
    const svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      class: "chart-svg",
      role: "img",
      "aria-label":
        label +
        " over " +
        values.length +
        " historical simulated samples. Values range from " +
        D.formatScore(min) +
        " to " +
        D.formatScore(max) +
        ". Sensor units are not documented.",
    });
    svg.append(
      svgEl("title", null, label + " (units: not documented) — historical simulated samples")
    );
    const ticks = 4;
    for (let index = 0; index < ticks; index += 1) {
      const fraction = index / (ticks - 1);
      const value = yMax - (yMax - yMin) * fraction;
      const yPos = y(value);
      svg.append(
        svgEl("line", {
          x1: left,
          y1: yPos.toFixed(2),
          x2: width - right,
          y2: yPos.toFixed(2),
          class: "chart-grid-line",
        })
      );
      svg.append(
        svgEl(
          "text",
          {
            x: left - 6,
            y: (yPos + 4).toFixed(2),
            "text-anchor": "end",
            class: "chart-label",
          },
          D.formatScore(value)
        )
      );
    }
    svg.append(
      svgEl("line", {
        x1: left,
        y1: top,
        x2: left,
        y2: top + innerHeight,
        class: "chart-axis",
      })
    );
    svg.append(
      svgEl("line", {
        x1: left,
        y1: top + innerHeight,
        x2: width - right,
        y2: top + innerHeight,
        class: "chart-axis",
      })
    );
    if (values.length === 1) {
      const dot = svgEl("circle", {
        cx: x(0).toFixed(2),
        cy: y(values[0]).toFixed(2),
        r: 3.5,
        class: "chart-dot-active",
      });
      dot.append(
        svgEl(
          "title",
          null,
          "Sample 1: " +
            D.formatScore(values[0]) +
            " at " +
            D.formatTimestamp(rows[0].timestamp)
        )
      );
      svg.append(dot);
    } else {
      const points = values
        .map(function (value, index) {
          return x(index).toFixed(2) + "," + y(value).toFixed(2);
        })
        .join(" ");
      svg.append(svgEl("polyline", { points: points, class: "chart-line" }));
    }
    rows.forEach(function (row, index) {
      if (row.is_active === true) {
        const dot = svgEl("circle", {
          cx: x(index).toFixed(2),
          cy: y(values[index]).toFixed(2),
          r: 3,
          class: "chart-dot-active",
        });
        dot.append(
          svgEl(
            "title",
            null,
            "Synthetic active sample " +
              (index + 1) +
              ": " +
              D.formatScore(values[index]) +
              " at " +
              D.formatTimestamp(row.timestamp)
          )
        );
        svg.append(dot);
      }
    });
    svg.append(
      svgEl(
        "text",
        { x: left, y: height - 8, class: "chart-label", "text-anchor": "start" },
        "Sample position 1"
      )
    );
    if (values.length > 1) {
      svg.append(
        svgEl(
          "text",
          {
            x: width - right,
            y: height - 8,
            class: "chart-label",
            "text-anchor": "end",
          },
          "Sample position " + values.length
        )
      );
    }
    return svg;
  }

  function buildChartCard(sensor, rows, summaryBySensor, sensorUnits) {
    const summaryRow = summaryBySensor[sensor] || {};
    return el(
      "article",
      { class: "chart-card" },
      el(
        "div",
        { class: "chart-head" },
        el("h3", { text: D.sensorLabel(sensor) }),
        el("span", { class: "unit-badge", text: "Units: " + sensorUnits })
      ),
      buildChart(sensor, D.sensorLabel(sensor), rows),
      el(
        "div",
        { class: "chart-legend" },
        el("span", null, el("span", { class: "legend-line" }), "Recorded simulated value"),
        el(
          "span",
          null,
          el("span", { class: "legend-dot" }),
          "Synthetic active-event sample"
        )
      ),
      D.definitionList(
        [
          ["Samples", D.formatNumber(summaryRow.n)],
          ["Mean", D.formatScore(summaryRow.mean)],
          ["Median", D.formatScore(summaryRow.median)],
          ["Min", D.formatScore(summaryRow.min)],
          ["P95", D.formatScore(summaryRow.p95)],
          ["Max", D.formatScore(summaryRow.max)],
        ],
        "chart-stats"
      ),
      el(
        "p",
        { class: "chart-caption" },
        "X-axis shows sample order in the returned data, not elapsed time. Historical simulated samples — not live telemetry."
      )
    );
  }

  function buildFlagsSection(flags) {
    const section = el("section", { class: "panel" }, el("h2", { text: "Evaluation flags" }));
    if (!flags) {
      section.append(
        D.notice(
          "info",
          "Choose an evaluation method",
          el(
            "p",
            null,
            "Select an evaluation method in the filters to show stored evaluation flags. Evaluation flags exist only for evaluation sessions at the primary 5% training alarm budget."
          )
        )
      );
      return section;
    }
    section.append(
      el(
        "p",
        { class: "muted" },
        "Method: " +
          D.formatRaw(flags.method_label) +
          " · Source phase: " +
          D.formatRaw(flags.source_phase) +
          " · Primary training alarm budget: " +
          D.formatRate(flags.train_alarm_rate) +
          "."
      )
    );
    if (!flags.available) {
      section.append(
        D.notice(
          "info",
          "No evaluation flags available",
                    el(
            "p",
            null,
            D.formatRaw(flags.note || "No evaluation flags are available for this session.")
          )
        )
      );
      return section;
    }
    const rows = Array.isArray(flags.rows) ? flags.rows : [];
    const columns = [
      {
        label: "Source line",
        numeric: true,
        render: function (row) { return D.formatNumber(row.source_line); },
      },
      {
        label: "Score",
        numeric: true,
        render: function (row) { return D.formatScore(row.score); },
      },
      {
        label: "Flagged",
        render: function (row) {
          return el(
            "span",
            { class: row.flagged === true ? "flag-yes" : "flag-no" },
            D.formatBool(row.flagged)
          );
        },
      },
    ];
    if (flags.source_phase === 3) {
      columns.push({
        label: "Triggered sensors",
        render: function (row) { return D.formatList(row.triggered_sensors); },
      });
    } else {
      columns.push(
        {
          label: "Explanation",
          render: function (row) { return D.formatRaw(row.explanation); },
        },
        {
          label: "Explanation value",
          numeric: true,
          render: function (row) { return D.formatScore(row.explanation_value); },
        }
      );
    }
    section.append(
      D.buildTable(columns, rows, "Stored evaluation flags — synthetic evaluation labels only.")
    );
    if (flags.truncated) {
      section.append(
        el(
          "p",
          { class: "table-note" },
          "Showing " +
            D.formatNumber(flags.returned_rows) +
            " of " +
            D.formatNumber(flags.total_rows) +
            " flag rows (limit " +
            D.formatNumber(flags.limit) +
            ")."
        )
      );
    }
    return section;
  }

  function buildSampleDetails(samples, samplesBlock, sensorColumns) {
    const shown = samples.slice(0, MAX_SAMPLE_ROWS);
    const columns = [
      {
        label: "Timestamp (as recorded)",
        render: function (row) { return D.formatTimestamp(row.timestamp); },
      },
      {
        label: "Source line",
        numeric: true,
        render: function (row) { return D.formatNumber(row.source_line); },
      },
    ];
    for (const sensor of sensorColumns) {
      columns.push({
        label: D.sensorLabel(sensor) + " (units: not documented)",
        numeric: true,
        render: (function (key) {
          return function (row) { return D.formatScore(row[key]); };
        })(sensor),
      });
    }
    columns.push(
      {
        label: "Condition",
        render: function (row) { return D.formatRaw(row.condition_label); },
      },
      {
        label: "Active",
        render: function (row) {
          return row.is_active === true
            ? "Yes (" + D.formatNumber(row.active_event_count) + " events)"
            : "No";
        },
      }
    );
    let text =
      "Showing " +
      D.formatNumber(shown.length) +
      " of " +
      D.formatNumber(samples.length) +
      " returned sample rows.";
    if (samplesBlock.truncated) {
      text +=
        " The API returned the first " +
        D.formatNumber(samplesBlock.returned_rows) +
        " of " +
        D.formatNumber(samplesBlock.total_rows) +
        " samples (limit " +
        D.formatNumber(samplesBlock.limit) +
        ").";
    }
    return el(
      "details",
      { class: "panel sample-details" },
      el(
        "summary",
        null,
        "Sample records (" +
          D.formatNumber(shown.length) +
          " of " +
          D.formatNumber(samples.length) +
          " returned rows shown)"
      ),
      el(
        "div",
        { class: "sample-details-body" },
        el(
          "p",
          null,
          "Recorded historical simulated rows. Sensor units are not documented. Timestamps are shown as recorded with no timezone."
        ),
        el("p", null, text),
        D.buildTable(columns, shown, "Returned historical simulated sample rows — not live telemetry.")
      )
    );
  }

  function renderTrendsContent(host, payload, catalogRow) {
    const session = payload.session || {};
    const machine = payload.machine || {};
    const notes = payload.notes || {};
    const sensorColumns =
      Array.isArray(payload.sensor_columns) && payload.sensor_columns.length
        ? payload.sensor_columns
        : D.SENSOR_KEYS;
    const sensorUnits = D.formatRaw(payload.sensor_units || "not documented");
    const samplesBlock = payload.samples || {};
    const samples = Array.isArray(samplesBlock.rows) ? samplesBlock.rows : [];
    const summaryBlock = payload.sensor_summary || {};
    const summaryRows = Array.isArray(summaryBlock.rows) ? summaryBlock.rows : [];
    const summaryBySensor = {};
    for (const row of summaryRows) summaryBySensor[row.sensor] = row;
    const eventsBlock = payload.events || {};
    const events = Array.isArray(eventsBlock.rows) ? eventsBlock.rows : [];
    const regimeBlock = payload.regime_runs || {};
    const regimeRows = Array.isArray(regimeBlock.rows) ? regimeBlock.rows : [];

    const metaPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Session metadata" }),
      el(
        "p",
        { class: "muted" },
        "Recorded historical simulated session; not live telemetry. Timestamps have no documented timezone."
      ),
      D.definitionList(
        [
          ["Session key", D.formatRaw(session.session_key)],
          ["Machine", D.formatRaw(machine.machine_id)],
          ["Machine type", D.formatRaw(machine.machine_type)],
          ["Split", D.formatRaw(catalogRow && catalogRow.split)],
          ["Start (as recorded)", D.formatTimestamp(session.start_timestamp)],
          ["End (as recorded)", D.formatTimestamp(session.end_timestamp)],
          ["Duration", D.formatDuration(session.duration_seconds)],
          ["Samples", D.formatNumber(session.sample_count)],
          ["Active samples", D.formatNumber(session.active_sample_count)],
          ["Active-row share", D.formatPercent(session.active_percentage)],
          ["Synthetic events", D.formatNumber(session.event_count)],
          ["Gap before", D.formatDuration(session.gap_before_seconds)],
        ],
        "meta-grid"
      )
    );

    const noticePanel = D.notice(
      "warning",
      "Historical simulated sensor records — not live telemetry",
      el("p", null, D.formatRaw(notes.simulated)),
      el(
        "p",
        null,
        "Sensor units: " +
          sensorUnits +
          ". Sensor units and valid ranges are not documented."
      ),
      el("p", null, D.formatRaw(notes.timestamps))
    );

    const charts = el(
      "div",
      { class: "chart-grid" },
      sensorColumns.map(function (sensor) {
        return buildChartCard(sensor, samples, summaryBySensor, sensorUnits);
      })
    );
    const chartsPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Sensor trends — historical simulated samples" }),
      el(
        "p",
        { class: "muted" },
        "Each chart shows recorded sample values for this session in historical simulated data. Sensor units are not documented. Orange markers show samples inside synthetic active events."
      ),
      samplesBlock.truncated
        ? D.notice(
            "info",
            "Sample row limit reached",
            "The API returned the first " +
              D.formatNumber(samplesBlock.returned_rows) +
              " of " +
              D.formatNumber(samplesBlock.total_rows) +
              " samples (limit " +
              D.formatNumber(samplesBlock.limit) +
              "). Charts and tables use the returned samples only."
          )
        : null,
      charts
    );

    const summaryColumns = [
      { label: "Sensor", render: function (row) { return D.sensorLabel(row.sensor); } },
      { label: "Units", render: function () { return sensorUnits; } },
      { label: "N", numeric: true, render: function (row) { return D.formatNumber(row.n); } },
      { label: "Mean", numeric: true, render: function (row) { return D.formatScore(row.mean); } },
      { label: "SD", numeric: true, render: function (row) { return D.formatScore(row.sd); } },
      { label: "Min", numeric: true, render: function (row) { return D.formatScore(row.min); } },
      { label: "P05", numeric: true, render: function (row) { return D.formatScore(row.p05); } },
      { label: "Median", numeric: true, render: function (row) { return D.formatScore(row.median); } },
      { label: "P75", numeric: true, render: function (row) { return D.formatScore(row.p75); } },
      { label: "P95", numeric: true, render: function (row) { return D.formatScore(row.p95); } },
      { label: "Max", numeric: true, render: function (row) { return D.formatScore(row.max); } },
      { label: "IQR", numeric: true, render: function (row) { return D.formatScore(row.iqr); } },
    ];
    const summaryPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Sensor summary (per session)" }),
      el(
        "p",
        { class: "muted" },
        "Descriptive statistics from existing Phase 2 outputs. Sensor units are not documented."
      ),
      D.buildTable(
        summaryColumns,
        summaryRows,
        "Historical simulated sensor summary — not live telemetry."
      ),
      el(
        "p",
        { class: "table-note" },
        "Stored Phase 2 statistics are displayed as-is; the dashboard does not recompute scores or statistics."
      )
    );

    const eventColumns = [
      { label: "Event ID", render: function (row) { return D.formatRaw(row.event_id); } },
      {
        label: "Fault type (synthetic)",
        render: function (row) { return D.formatRaw(row.fault_type); },
      },
      {
        label: "Start (as recorded)",
        render: function (row) { return D.formatTimestamp(row.start_timestamp); },
      },
      {
        label: "End (as recorded)",
        render: function (row) { return D.formatTimestamp(row.end_timestamp); },
      },
      {
        label: "Duration",
        numeric: true,
        render: function (row) { return D.formatDuration(row.duration_seconds); },
      },
      {
        label: "Samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.sample_count); },
      },
      {
        label: "Overlap samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.overlap_sample_count); },
      },
      {
        label: "Overlaps another event at every sample",
        render: function (row) { return D.formatBool(row.always_overlapped); },
      },
    ];
    const eventsPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Synthetic events in this session" }),
      el(
        "p",
        { class: "muted" },
        "Event IDs and fault types are synthetic annotations, not confirmed physical faults."
      ),
      D.buildTable(eventColumns, events, "Synthetic historical event annotations — not live telemetry.")
    );

    const regimeColumns = [
      {
        label: "Run",
        numeric: true,
        render: function (row) { return D.formatNumber(row.run_index); },
      },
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
        label: "Duration",
        numeric: true,
        render: function (row) { return D.formatDuration(row.duration_seconds); },
      },
      {
        label: "Synthetic active-event samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.active_sample_count); },
      },
    ];
    const regimePanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Regime runs" }),
      el(
        "p",
        { class: "muted" },
        "Existing Phase 2 regime runs for this historical simulated session."
      ),
      D.buildTable(regimeColumns, regimeRows, "Historical simulated regime runs — not live telemetry.")
    );

    host.replaceChildren(
      noticePanel,
      metaPanel,
      chartsPanel,
      summaryPanel,
      eventsPanel,
      buildFlagsSection(payload.flags),
      regimePanel,
      buildSampleDetails(samples, samplesBlock, sensorColumns)
    );
  }

  async function renderSensorTrends(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const header = D.buildPageHeader(
      "Sensor Trends",
      "Historical simulated sensor records for one session. Not live telemetry. Sensor units are not documented."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/sessions?limit=5000", { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/sensor-trends" }));
      return;
    }
    if (!isCurrent()) return;

    const catalogRows =
      catalog.sessions && Array.isArray(catalog.sessions.rows) ? catalog.sessions.rows : [];
    if (!catalogRows.length) {
      app.replaceChildren(
        header,
        D.emptyState("No sessions are available in the output data.")
      );
      return;
    }

    const machines = [];
    const seenMachines = new Set();
    for (const row of catalogRows) {
      if (!seenMachines.has(row.machine_id)) {
        seenMachines.add(row.machine_id);
        machines.push({ machine_id: row.machine_id, machine_type: row.machine_type });
      }
    }
    const requestedMachine = params.get("machine_id") || "";
    const requestedSession = params.get("session_id") || "";
    const requestedMethod = params.get("method") || "";
    const machineId = requestedMachine || (machines.length ? machines[0].machine_id : "");
    const machineKnown = machines.some(function (machine) {
      return machine.machine_id === machineId;
    });
    const sessionsForMachine = machineKnown
      ? catalogRows.filter(function (row) { return row.machine_id === machineId; })
      : [];
    const noSessionsForMachine = machineKnown && sessionsForMachine.length === 0;
    let sessionId = requestedSession;
    let sessionKnown = false;
    if (machineKnown && !noSessionsForMachine) {
      if (!requestedSession) sessionId = String(sessionsForMachine[0].session_id);
      sessionKnown = sessionsForMachine.some(function (row) {
        return String(row.session_id) === String(sessionId);
      });
    } else if (noSessionsForMachine) {
      sessionId = "";
    }

    const machineOptions = machines.map(function (machine) {
      return {
        value: machine.machine_id,
        label: machine.machine_id + " · " + D.formatRaw(machine.machine_type),
      };
    });
    if (!machineKnown) {
      machineOptions.push({ value: machineId, label: machineId + " (not in available data)" });
    }
    const sessionOptions = sessionsForMachine.map(function (row) {
      return {
        value: String(row.session_id),
        label:
          "Session " +
          row.session_id +
          " · " +
          D.formatRaw(row.split) +
          " · " +
          D.formatNumber(row.sample_count) +
          " samples · " +
          D.formatNumber(row.event_count) +
          " events",
      };
    });
    if (!sessionKnown && sessionId) {
      sessionOptions.push({
        value: String(sessionId),
        label: "Session " + sessionId + " (not available for this machine)",
      });
    }
    if (noSessionsForMachine) {
      sessionOptions.push({ value: "", label: "No sessions available" });
    }
    const hasExplicitFilter = Boolean(requestedMachine || requestedSession || requestedMethod);
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "trends-machine",
          "Machine",
          machineOptions,
          machineId,
          function (event) {
            const nextMachine = event.target.value;
            const nextSessions = catalogRows.filter(function (row) {
              return row.machine_id === nextMachine;
            });
            const nextSession = nextSessions.length ? String(nextSessions[0].session_id) : "";
            D.navigate("/sensor-trends", {
              machine_id: nextMachine,
              session_id: nextSession,
              method: requestedMethod,
            });
          }
        ),
        D.selectControl(
          "trends-session",
          "Session",
          sessionOptions,
          String(sessionId),
          function (event) {
            D.navigate("/sensor-trends", {
              machine_id: machineId,
              session_id: event.target.value,
              method: requestedMethod,
            });
          }
        ),
        D.selectControl(
          "trends-method",
          "Evaluation method",
          methodSelectOptions(requestedMethod),
          requestedMethod,
          function (event) {
            D.navigate("/sensor-trends", {
              machine_id: machineId,
              session_id: String(sessionId),
              method: event.target.value,
            });
          }
        ),
      ],
      hasExplicitFilter ? D.resetLink("/sensor-trends") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!machineKnown) {
      const message =
        "Unknown machine_id '" + machineId + "'. Choose a valid machine or reset the filters.";
      contentHost.replaceChildren(
        D.buildErrorPanel(new D.ApiError(400, "invalid_filter", message), {
          resetHref: "/sensor-trends",
        })
      );
      return;
    }
    if (noSessionsForMachine) {
      contentHost.replaceChildren(
        el(
          "section",
          { class: "panel", role: "status" },
          el("h2", { text: "No sessions available for this machine" }),
          D.emptyState(
            "No sessions are available for machine " +
              machineId +
              ". Choose another machine or reset the filters."
          ),
          el("div", { class: "error-actions" }, D.resetLink("/sensor-trends"))
        )
      );
      return;
    }
    if (!sessionKnown) {
      const message =
        "Unknown session " +
        sessionId +
        " for machine " +
        machineId +
        ". Choose a valid session or reset the filters.";
      contentHost.replaceChildren(
        D.buildErrorPanel(new D.ApiError(400, "invalid_filter", message), {
          resetHref: "/sensor-trends",
        })
      );
      return;
    }

    const resolved = {
      machine_id: machineId,
      session_id: String(sessionId),
      method: requestedMethod,
    };
    if (window.location.pathname + window.location.search !== D.buildPath("/sensor-trends", resolved)) {
      D.replaceCurrentUrl("/sensor-trends", resolved);
    }

    contentHost.append(D.loadingPanel("Loading historical simulated sensor records…"));
    const query = new URLSearchParams();
    query.set("machine_id", machineId);
    query.set("session_id", String(sessionId));
    query.set("limit", "1000");
    if (requestedMethod) query.set("method", requestedMethod);
    let payload;
    try {
      payload = await D.fetchJson("/api/sensor-trends?" + query.toString(), { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(
        D.buildErrorPanel(error, {
          resetHref: D.buildPath("/sensor-trends", {
            machine_id: machineId,
            session_id: String(sessionId),
          }),
        })
      );
      return;
    }
    if (!isCurrent()) return;
    const catalogRow =
      sessionsForMachine.find(function (row) {
        return String(row.session_id) === String(sessionId);
      }) || null;
    renderTrendsContent(contentHost, payload, catalogRow);
  }

  D.registerPage("sensor-trends", renderSensorTrends);
})();
