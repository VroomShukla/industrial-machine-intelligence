(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const app = D.app;
  const ROW_LIMIT = 5000;
  const FLAG_LIMIT = 1000;

  function tableBlock(payload, name) {
    const tables =
      payload && payload.tables && typeof payload.tables === "object" ? payload.tables : {};
    const block = tables[name] && typeof tables[name] === "object" ? tables[name] : {};
    return {
      block: block,
      rows: Array.isArray(block.rows) ? block.rows : [],
    };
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

  function methodOptions(selectedMethod) {
    const options = D.METHOD_OPTIONS.map(function (option) {
      return { value: option.value, label: option.label };
    });
    if (
      selectedMethod &&
      !options.some(function (option) { return option.value === selectedMethod; })
    ) {
      options.push({ value: selectedMethod, label: selectedMethod + " (unknown method)" });
    }
    return options;
  }

  function flagOptions(allowedFlags, selectedFlag) {
    const options = [{ value: "", label: "All synthetic fault types" }];
    const flags = Array.isArray(allowedFlags) ? allowedFlags : [];
    for (const faultType of flags) {
      options.push({ value: String(faultType), label: String(faultType) });
    }
    if (
      selectedFlag &&
      !options.some(function (option) { return String(option.value) === selectedFlag; })
    ) {
      options.push({ value: selectedFlag, label: selectedFlag + " (unknown fault type)" });
    }
    return options;
  }

  function machineOptions(machines, selectedMachine) {
    const options = [{ value: "", label: "All machines" }];
    const seen = new Set();
    for (const machine of machines) {
      if (!machine.machine_id || seen.has(machine.machine_id)) continue;
      seen.add(machine.machine_id);
      options.push({ value: machine.machine_id, label: D.formatRaw(machine.machine_id) });
    }
    if (selectedMachine && !seen.has(selectedMachine)) {
      options.push({
        value: selectedMachine,
        label: selectedMachine + " (not in available data)",
      });
    }
    return options;
  }

  function sessionOptions(sessions, selectedMachine, selectedSession) {
    const options = [
      {
        value: "",
        label: selectedMachine ? "All sessions" : "All sessions (choose a machine first)",
      },
    ];
    for (const row of sessions) {
      options.push({
        value: String(row.session_id),
        label:
          "Session " +
          D.formatRaw(row.session_id) +
          " · " +
          D.formatRaw(row.session_key) +
          " · " +
          D.formatNumber(row.sample_count) +
          " samples · " +
          D.formatNumber(row.event_count) +
          " events",
      });
    }
    if (
      selectedSession &&
      !options.some(function (option) { return String(option.value) === selectedSession; })
    ) {
      options.push({
        value: selectedSession,
        label: "Session " + selectedSession + " (not available for this machine)",
      });
    }
    return options;
  }

  function timelineOffset(value) {
    if (value === null || value === undefined || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) && number >= 0 ? number : null;
  }

  function buildTimeline(events) {
    if (!events.length) {
      return D.emptyState("No synthetic events match the current filters.");
    }
    const groups = new Map();
    for (const row of events) {
      const key =
        D.formatRaw(row.machine_id) + " · " + D.formatRaw(row.session_key);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    const list = el("div", { class: "timeline-list" });
    for (const entry of groups.entries()) {
      const key = entry[0];
      const rows = entry[1].slice().sort(function (left, right) {
        const leftStart = timelineOffset(left.start_offset_seconds);
        const rightStart = timelineOffset(right.start_offset_seconds);
        return (
          (leftStart === null ? Infinity : leftStart) -
          (rightStart === null ? Infinity : rightStart)
        );
      });
      let maxEnd = 0;
      for (const row of rows) {
        const start = timelineOffset(row.start_offset_seconds);
        const end = timelineOffset(row.end_offset_seconds);
        if (start !== null && end !== null) {
          maxEnd = Math.max(maxEnd, start, end);
        }
      }
      const scaleMax = maxEnd > 0 ? maxEnd : 1;
      const group = el(
        "div",
        { class: "timeline-group", role: "group", "aria-label": "Synthetic event timeline for " + key },
        el("h3", { text: key })
      );
      for (const row of rows) {
        const start = timelineOffset(row.start_offset_seconds);
        const end = timelineOffset(row.end_offset_seconds);
        let bar;
        if (start === null || end === null || end < start) {
          bar = el("span", {
            class: "timeline-unavailable",
            text: "Stored offsets are not available for this event.",
          });
        } else {
          const left = scaleMax > 0 ? Math.min(100, (start / scaleMax) * 100) : 0;
          const rawWidth = scaleMax > 0 ? ((end - start) / scaleMax) * 100 : 100;
          const width = Math.max(2, Math.min(100 - left, rawWidth));
          bar = el("span", {
            class: "timeline-bar",
            style:
              "left: " + left.toFixed(2) + "%; width: " + width.toFixed(2) + "%;",
            title:
              D.formatRaw(row.event_id) +
              " — synthetic " +
              D.formatRaw(row.fault_type) +
              " — stored offsets " +
              D.formatNumber(start, 2) +
              " s to " +
              D.formatNumber(end, 2) +
              " s. Not a confirmed physical fault.",
          });
        }
        group.append(
          el(
            "div",
            { class: "timeline-row" },
            el(
              "div",
              { class: "timeline-label" },
              el("strong", { text: D.formatRaw(row.event_id) }),
              el("span", {
                class: "timeline-sub",
                text:
                  "Synthetic " +
                  D.formatRaw(row.fault_type) +
                  " · offset " +
                  (start === null ? "—" : D.formatNumber(start, 2) + " s") +
                  " to " +
                  (end === null ? "—" : D.formatNumber(end, 2) + " s"),
              })
            ),
            el("div", { class: "timeline-track-cell", "aria-hidden": "true" }, bar)
          )
        );
      }
      group.append(
        el(
          "div",
          { class: "timeline-axis" },
          el("span", { text: "Stored session offset 0 s" }),
          el("span", { text: "Stored session offset " + D.formatNumber(maxEnd, 2) + " s" })
        )
      );
      list.append(group);
    }
    return list;
  }

  function buildFlagsSection(state, resetHref) {
    const section = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Statistical and ML evaluation flags" }),
      el(
        "p",
        { class: "muted" },
        "Stored evaluation flags from existing Phase 3 and Phase 4 outputs. Flags are evaluation results on synthetic labels, not live anomaly detections."
      )
    );
    if (state.flagsError) {
      section.append(D.buildErrorPanel(state.flagsError, { resetHref: resetHref }));
      return section;
    }
    if (!state.method) {
      section.append(
        D.notice(
          "info",
          "Choose an evaluation method",
          el(
            "p",
            null,
            "Select an evaluation method in the filters to show stored statistical or ML evaluation flags for the selected session. Evaluation flags exist only for evaluation sessions at the primary 5% training alarm budget."
          )
        )
      );
      return section;
    }
    if (!state.flagsPayload) {
      section.append(
        D.notice(
          "info",
          "Choose a session",
          el(
            "p",
            null,
            "Choose a machine and session in the filters to show stored evaluation flags for the selected method. Evaluation flags exist only for evaluation sessions at the primary 5% training alarm budget."
          )
        )
      );
      return section;
    }
    const flags = state.flagsPayload;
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
      D.buildTable(
        columns,
        rows,
        "Stored evaluation flags — synthetic evaluation labels only."
      )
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

  function renderEventsContent(host, payload, flagState, resetHref) {
    const notes = payload.notes || {};
    const sessions = tableBlock(payload, "sessions");
    const events = tableBlock(payload, "events");
    const overlaps = tableBlock(payload, "event_overlaps");
    const regimeRuns = tableBlock(payload, "regime_runs");

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Synthetic events",
        D.formatNumber(events.block.total_rows),
        "Event labels are annotations only"
      ),
      D.statCard(
        "Sessions in view",
        D.formatNumber(sessions.block.total_rows),
        "Historical simulated sessions"
      ),
      D.statCard(
        "Overlap pairs",
        D.formatNumber(overlaps.block.total_rows),
        "Overlapping synthetic event pairs"
      ),
      D.statCard(
        "Regime runs",
        D.formatNumber(regimeRuns.block.total_rows),
        "Existing Phase 2 regime runs"
      )
    );

    const noticePanel = D.notice(
      "warning",
      "Synthetic event annotations — not confirmed physical faults",
      el("p", null, D.formatRaw(notes.synthetic_labels)),
      el("p", null, D.formatRaw(notes.overlaps)),
      el(
        "p",
        null,
        "Historical simulated records only. Not live telemetry. Timestamps are shown as recorded with no timezone assigned."
      )
    );

    const timelineSection = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Synthetic event timeline" }),
      el(
        "p",
        { class: "muted" },
        "Bars use stored event start and end offsets from existing Phase 2 outputs. Event IDs and fault types are synthetic annotations, not confirmed physical faults. Timeline positions are not live telemetry."
      ),
      buildTimeline(events.rows),
      el(
        "p",
        { class: "table-note" },
        "Historical simulated event annotations only. Timestamps have no documented timezone."
      )
    );
    limitNote(timelineSection, events.block);

    const eventColumns = [
      { label: "Event ID", render: function (row) { return D.formatRaw(row.event_id); } },
      {
        label: "Fault type (synthetic)",
        render: function (row) { return D.formatRaw(row.fault_type); },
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
        label: "Solo samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.solo_sample_count); },
      },
      {
        label: "Overlaps another event at every sample",
        render: function (row) { return D.formatBool(row.always_overlapped); },
      },
    ];
    const eventsPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Synthetic events" }),
      el(
        "p",
        { class: "muted" },
        "Event IDs and fault types are synthetic annotations, not confirmed physical faults. Overlap counts describe synthetic event annotations only."
      ),
      D.buildTable(
        eventColumns,
        events.rows,
        "Synthetic historical event annotations — not confirmed physical faults or live telemetry."
      )
    );
    limitNote(eventsPanel, events.block);

    const overlapColumns = [
      { label: "Event A", render: function (row) { return D.formatRaw(row.event_id_a); } },
      { label: "Event B", render: function (row) { return D.formatRaw(row.event_id_b); } },
      {
        label: "Fault type A (synthetic)",
        render: function (row) { return D.formatRaw(row.fault_type_a); },
      },
      {
        label: "Fault type B (synthetic)",
        render: function (row) { return D.formatRaw(row.fault_type_b); },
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
        label: "Shared samples",
        numeric: true,
        render: function (row) { return D.formatNumber(row.shared_sample_count); },
      },
    ];
    const overlapPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Overlapping synthetic events" }),
      el(
        "p",
        { class: "muted" },
        "Each row lists a synthetic event pair that shares samples. Both synthetic events remain active during shared samples. These annotations are not confirmed physical faults."
      ),
      D.buildTable(
        overlapColumns,
        overlaps.rows,
        "Synthetic overlap pairs — annotations only, not live telemetry."
      )
    );
    limitNote(overlapPanel, overlaps.block);

    const regimeColumns = [
      { label: "Machine", render: function (row) { return D.formatRaw(row.machine_id); } },
      { label: "Session", render: function (row) { return D.formatRaw(row.session_key); } },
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
        "Existing Phase 2 regime runs for the selected view. Not live telemetry."
      ),
      D.buildTable(
        regimeColumns,
        regimeRuns.rows,
        "Historical simulated regime runs — not live telemetry."
      )
    );
    limitNote(regimePanel, regimeRuns.block);

    host.replaceChildren(
      noticePanel,
      stats,
      timelineSection,
      eventsPanel,
      overlapPanel,
      regimePanel,
      buildFlagsSection(flagState, resetHref)
    );
  }

  async function renderEvents(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const header = D.buildPageHeader(
      "Events / Anomaly Timelines",
      "Synthetic event annotations, overlap records, regime runs, and stored evaluation flags. Not confirmed physical faults. Not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let catalog;
    try {
      catalog = await D.fetchJson("/api/events?limit=" + ROW_LIMIT, { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/events" }));
      return;
    }
    if (!isCurrent()) return;

    const requestedMachine = params.get("machine_id") || "";
    const requestedSession = params.get("session_id") || "";
    const requestedFault = params.get("fault_type") || "";
    const requestedMethod = params.get("method") || "";
    const catalogSessions = tableBlock(catalog, "sessions").rows;
    const machineKnown =
      Boolean(requestedMachine) &&
      catalogSessions.some(function (row) { return row.machine_id === requestedMachine; });
    const sessionsForMachine = requestedMachine
      ? catalogSessions.filter(function (row) { return row.machine_id === requestedMachine; })
      : [];
    const sessionKnown =
      Boolean(requestedSession) &&
      sessionsForMachine.some(function (row) {
        return String(row.session_id) === requestedSession;
      });

    const sessionControl = D.selectControl(
      "events-session",
      "Session",
      sessionOptions(sessionsForMachine, requestedMachine, requestedSession),
      requestedSession,
      function (event) {
        D.navigate("/events", {
          machine_id: requestedMachine,
          session_id: event.target.value,
          fault_type: requestedFault,
          method: requestedMethod,
        });
      }
    );
    const sessionSelect = sessionControl.querySelector("select");
    if (sessionSelect) {
      sessionSelect.disabled = !(
        requestedMachine &&
        machineKnown &&
        sessionsForMachine.length > 0
      );
    }

    const hasExplicitFilter = Boolean(
      requestedMachine || requestedSession || requestedFault || requestedMethod
    );
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "events-machine",
          "Machine",
          machineOptions(catalogSessions, requestedMachine),
          requestedMachine,
          function (event) {
            D.navigate("/events", {
              machine_id: event.target.value,
              session_id: "",
              fault_type: requestedFault,
              method: requestedMethod,
            });
          }
        ),
        sessionControl,
        D.selectControl(
          "events-fault",
          "Synthetic fault type",
          flagOptions(catalog.allowed_fault_types, requestedFault),
          requestedFault,
          function (event) {
            D.navigate("/events", {
              machine_id: requestedMachine,
              session_id: requestedSession,
              fault_type: event.target.value,
              method: requestedMethod,
            });
          }
        ),
        D.selectControl(
          "events-method",
          "Evaluation method",
          methodOptions(requestedMethod),
          requestedMethod,
          function (event) {
            D.navigate("/events", {
              machine_id: requestedMachine,
              session_id: requestedSession,
              fault_type: requestedFault,
              method: event.target.value,
            });
          }
        ),
      ],
      hasExplicitFilter ? D.resetLink("/events") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    let payload = catalog;
    const needsFilteredFetch = Boolean(requestedMachine || requestedSession || requestedFault);
    if (needsFilteredFetch) {
      contentHost.append(D.loadingPanel("Loading filtered historical simulated events…"));
      const query = new URLSearchParams();
      query.set("limit", String(ROW_LIMIT));
      if (requestedMachine) query.set("machine_id", requestedMachine);
      if (requestedSession) query.set("session_id", requestedSession);
      if (requestedFault) query.set("fault_type", requestedFault);
      try {
        payload = await D.fetchJson("/api/events?" + query.toString(), { signal: signal });
      } catch (error) {
        if (D.isAbort(error)) throw error;
        if (!isCurrent()) return;
        contentHost.replaceChildren(
          D.buildErrorPanel(error, { resetHref: "/events" })
        );
        return;
      }
      if (!isCurrent()) return;
    }

    const flagState = { method: requestedMethod, flagsPayload: null, flagsError: null };
    const canLoadFlags =
      Boolean(requestedMethod) &&
      Boolean(requestedMachine) &&
      Boolean(requestedSession) &&
      machineKnown &&
      sessionKnown;
    if (canLoadFlags) {
      const flagQuery = new URLSearchParams();
      flagQuery.set("machine_id", requestedMachine);
      flagQuery.set("session_id", requestedSession);
      flagQuery.set("method", requestedMethod);
      flagQuery.set("limit", String(FLAG_LIMIT));
      try {
        const trendPayload = await D.fetchJson(
          "/api/sensor-trends?" + flagQuery.toString(),
          { signal: signal }
        );
        if (!isCurrent()) return;
        flagState.flagsPayload = trendPayload ? trendPayload.flags : null;
      } catch (error) {
        if (D.isAbort(error)) throw error;
        if (!isCurrent()) return;
        flagState.flagsError = error;
      }
    }
    if (!isCurrent()) return;

    const flagResetHref = D.buildPath("/events", {
      machine_id: requestedMachine,
      session_id: requestedSession,
      fault_type: requestedFault,
    });
    renderEventsContent(contentHost, payload, flagState, flagResetHref);
  }

  D.registerPage("events", renderEvents);
})();
