(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const app = D.app;

  function machineOptionsFromRows(rows, selectedMachine) {
    const seen = new Map();
    for (const row of rows) {
      if (!seen.has(row.machine_id)) {
        seen.set(row.machine_id, {
          value: row.machine_id,
          label: D.formatRaw(row.machine_id) + " · " + D.formatRaw(row.machine_type),
        });
      }
    }
    const options = [{ value: "", label: "All machines" }].concat(Array.from(seen.values()));
    if (selectedMachine && !seen.has(selectedMachine)) {
      options.push({ value: selectedMachine, label: selectedMachine + " (not in available data)" });
    }
    return options;
  }

  function splitOptions(allowedSplits, selectedSplit) {
    const options = [{ value: "", label: "All splits" }];
    const splits = Array.isArray(allowedSplits) && allowedSplits.length
      ? allowedSplits
      : ["train", "eval"];
    for (const split of splits) {
      options.push({ value: split, label: String(split).toUpperCase() });
    }
    if (
      selectedSplit &&
      !options.some(function (option) { return String(option.value) === selectedSplit; })
    ) {
      options.push({ value: selectedSplit, label: selectedSplit + " (unknown split)" });
    }
    return options;
  }

  function renderSessionsContent(host, payload) {
    const summary = payload.summary || {};
    const notes = payload.notes || {};
    const sessionsBlock = payload.sessions || {};
    const rows = Array.isArray(sessionsBlock.rows) ? sessionsBlock.rows : [];

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Sessions",
        D.formatNumber(summary.session_count),
        D.formatNumber(summary.returned_session_count) + " returned in this view"
      ),
      D.statCard(
        "Recorded session time",
        D.formatDuration(summary.recorded_duration_seconds),
        D.formatNumber(summary.recorded_duration_seconds) + " recorded seconds"
      ),
      D.statCard(
        "Total samples",
        D.formatNumber(summary.sample_count),
        "Across matching historical sessions"
      ),
      D.statCard(
        "Active samples",
        D.formatNumber(summary.active_sample_count),
        "Rows inside synthetic active events"
      ),
      D.statCard(
        "Active-row share",
        D.formatPercent(summary.active_percentage),
        "Recorded active-row share only"
      ),
      D.statCard(
        "Sessions with events",
        D.formatNumber(summary.sessions_with_events),
        "Sessions with synthetic event labels"
      )
    );

    const columns = [
      { label: "Session", render: function (row) { return D.formatRaw(row.session_key); } },
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      {
        label: "Split",
        render: function (row) {
          return el("span", { class: "split-badge", text: D.formatRaw(row.split) });
        },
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
        label: "Active samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.active_sample_count); },
      },
      {
        label: "Active %",
        numeric: true,
        render: function (row) { return D.formatPercent(row.active_percentage); },
      },
      {
        label: "Events",
        numeric: true,
        render: function (row) { return D.formatNumber(row.event_count); },
      },
      {
        label: "Gap before",
        render: function (row) { return D.formatDuration(row.gap_before_seconds); },
      },
      {
        label: "Trends",
        render: function (row) {
          return el(
            "a",
            {
              href: D.buildPath("/sensor-trends", {
                machine_id: row.machine_id,
                session_id: row.session_id,
              }),
              "data-link": true,
            },
            "View trends"
          );
        },
      },
    ];

    const children = [
      D.notice(
        "warning",
        "Historical simulated session records — not live telemetry",
        el("p", null, D.formatRaw(notes.utilization)),
        el("p", null, D.formatRaw(notes.timestamps))
      ),
      stats,
    ];

    if (sessionsBlock.truncated) {
      children.push(
        D.notice(
          "info",
          "Session row limit reached",
          "Showing the first " +
            D.formatNumber(sessionsBlock.returned_rows) +
            " of " +
            D.formatNumber(sessionsBlock.total_rows) +
            " sessions (limit " +
            D.formatNumber(sessionsBlock.limit) +
            ")."
        )
      );
    }

    children.push(
      el(
        "section",
        { class: "panel" },
        el("h2", { text: "Sessions" }),
        el(
          "p",
          { class: "muted" },
          "Shows recorded session time and active-row share only. Physical machine utilization is not defined by this dataset."
        ),
        D.buildTable(columns, rows, "Historical simulated sessions — not live telemetry."),
        el(
          "p",
          { class: "table-note" },
          "Timestamps are shown as recorded with no timezone assigned. Active-row share is not a physical utilization measurement."
        )
      )
    );

    host.replaceChildren(...children);
  }

  async function renderSessions(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const machineId = params.get("machine_id") || "";
    const split = params.get("split") || "";
    const header = D.buildPageHeader(
      "Sessions / Utilization",
      "Recorded historical simulated sessions and active-row share. Physical utilization is not defined by this dataset. Not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/sessions?limit=5000", { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/sessions" }));
      return;
    }
    if (!isCurrent()) return;

    const catalogRows =
      catalog.sessions && Array.isArray(catalog.sessions.rows) ? catalog.sessions.rows : [];
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "sessions-machine",
          "Machine",
          machineOptionsFromRows(catalogRows, machineId),
          machineId,
          function (event) {
            D.navigate("/sessions", { machine_id: event.target.value, split: split });
          }
        ),
        D.selectControl(
          "sessions-split",
          "Split",
          splitOptions(catalog.allowed_splits, split),
          split,
          function (event) {
            D.navigate("/sessions", { machine_id: machineId, split: event.target.value });
          }
        ),
      ],
      machineId || split ? D.resetLink("/sessions") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!machineId && !split) {
      renderSessionsContent(contentHost, catalog);
      return;
    }

    contentHost.append(D.loadingPanel("Loading filtered historical simulated sessions…"));
    const query = new URLSearchParams();
    query.set("limit", "5000");
    if (machineId) query.set("machine_id", machineId);
    if (split) query.set("split", split);
    let filtered;
    try {
      filtered = await D.fetchJson("/api/sessions?" + query.toString(), { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(D.buildErrorPanel(error, { resetHref: "/sessions" }));
      return;
    }
    if (!isCurrent()) return;
    renderSessionsContent(contentHost, filtered);
  }

  D.registerPage("sessions", renderSessions);
})();
