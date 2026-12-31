(function () {
  "use strict";

  const D = window.IMIDashboard;
  const el = D.el;
  const app = D.app;

  function methodSummary(methods) {
    if (!Array.isArray(methods)) return "—";
    const labels = methods
      .map(function (method) {
        if (typeof method === "string") return method;
        if (method && typeof method === "object") {
          return method.label || method.name || "";
        }
        return "";
      })
      .filter(Boolean);
    return labels.length ? labels.join(", ") : "—";
  }

  function warningList(map, emptyText) {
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

  function buildMachineCard(machine) {
    const latest = machine.latest_record || {};
    const sensors = el("dl", { class: "sensor-mini-grid" });
    for (const key of D.SENSOR_KEYS) {
      sensors.append(el("dt", { text: D.sensorLabel(key) }));
      sensors.append(el("dd", { text: D.formatScore(latest[key]) }));
    }
    return el(
      "article",
      { class: "machine-card" },
      el(
        "div",
        { class: "card-head" },
        el("h3", { text: D.formatRaw(machine.machine_id) }),
        el("span", { class: "tag tag-outline", text: D.formatRaw(machine.machine_type) })
      ),
      D.definitionList(
        [
          ["Rows", D.formatNumber(machine.row_count)],
          ["Sessions", D.formatNumber(machine.session_count)],
          ["Synthetic events", D.formatNumber(machine.event_count)],
          ["Active rows", D.formatNumber(machine.active_row_count)],
        ],
        "mini-stats"
      ),
      el(
        "div",
        { class: "latest-record" },
        el("h4", { text: "Latest recorded simulated row" }),
        el("p", { class: "muted" }, "Last row in the historical simulated file. Not live telemetry."),
        D.definitionList([
          ["Timestamp (as recorded)", D.formatTimestamp(latest.timestamp)],
          ["Session", D.formatRaw(latest.session_key)],
          ["Condition", D.formatRaw(latest.condition_label)],
          [
            "Active",
            D.formatBool(latest.is_active) +
              " (" +
              D.formatNumber(latest.active_event_count) +
              " active events)",
          ],
          ["Source line", D.formatNumber(latest.source_line)],
        ]),
        el("p", { class: "unit-note", text: "Sensor readings — units: not documented" }),
        sensors
      )
    );
  }

  function renderOverviewContent(host, payload) {
    const dataset = payload.dataset || {};
    const validation = payload.validation || {};
    const phase3 = payload.phase3 || {};
    const phase4 = payload.phase4 || {};
    const provenance = payload.provenance || {};
    const source = provenance.source || {};
    const notes = payload.notes || {};
    const phase3Dataset = phase3.dataset || {};
    const phase4Dataset = phase4.dataset || {};
    const machines = Array.isArray(payload.machines) ? payload.machines : [];

    const stats = el(
      "div",
      { class: "stat-grid" },
      D.statCard(
        "Recorded rows",
        D.formatNumber(dataset.row_count),
        D.formatNumber(dataset.active_row_count) + " active rows"
      ),
      D.statCard(
        "Sessions",
        D.formatNumber(dataset.session_count),
        "Historical recorded sessions"
      ),
      D.statCard(
        "Synthetic events",
        D.formatNumber(dataset.event_count),
        "Event labels are annotations only"
      ),
      D.statCard(
        "Active-row share",
        D.formatPercent(dataset.active_percentage),
        "Share of rows with active events"
      ),
      D.statCard(
        "Simulated machines",
        D.formatNumber(dataset.machine_count),
        D.formatList(dataset.machine_ids)
      ),
      D.statCard(
        "Validation warnings",
        D.formatNumber(validation.warning_count),
        validation.is_valid ? "Validation status: valid" : "Validation status: review needed"
      )
    );

    const machineSection = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Machine snapshots" }),
      el(
        "p",
        { class: "muted" },
        "Counts come from the processed manifest. The latest row is the last recorded historical simulated row, not live telemetry."
      ),
      el(
        "div",
        { class: "machine-grid" },
        machines.length
          ? machines.map(buildMachineCard)
          : D.emptyState("No machines match the current filter.")
      )
    );

    const validationPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Validation" }),
      D.definitionList([
        ["Status", validation.is_valid ? "Valid" : "Review needed"],
        ["Rows read", D.formatNumber(validation.rows_read)],
        ["Rows parsed", D.formatNumber(validation.rows_parsed)],
        ["Rows with errors", D.formatNumber(validation.rows_with_errors)],
        ["Errors", D.formatNumber(validation.error_count)],
        ["Warnings", D.formatNumber(validation.warning_count)],
      ]),
      el("p", { class: "unit-note", text: "Validation warnings by code" }),
      warningList(validation.warnings_by_code, "No validation warnings recorded."),
      el("p", { class: "unit-note", text: "Validation errors by code" }),
      warningList(validation.errors_by_code, "No validation errors recorded.")
    );

    const phasePanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Phase 3 and Phase 4 context" }),
      D.definitionList([
        ["Phase 3 methods", methodSummary(phase3.methods)],
        [
          "Phase 3 train / eval rows",
          D.formatNumber(phase3Dataset.training_row_count) +
            " / " +
            D.formatNumber(phase3Dataset.evaluation_row_count),
        ],
        [
          "Phase 3 primary alarm budget",
          D.formatRate(phase3Dataset.primary_train_alarm_rate),
        ],
        ["Phase 4 methods", methodSummary(phase4.methods)],
        [
          "Phase 4 strict improvements",
          D.formatNumber(phase4.strict_improvement_count) +
            " of " +
            D.formatNumber(phase4.improvement_check_count) +
            " checks",
        ],
        ["Phase 4 improvement rule", D.formatRaw(phase4.improvement_rule)],
      ])
    );

    const notesPanel = el(
      "section",
      { class: "panel" },
      el("h2", { text: "Provenance and notes" }),
      D.definitionList([
        ["Source path", D.formatRaw(source.path)],
        ["Source rows", D.formatNumber(source.row_count)],
        ["SHA-256", el("code", { class: "hash", text: D.formatRaw(source.sha256) })],
        [
          "Pipeline / schema",
          D.formatRaw(provenance.pipeline_version) +
            " / " +
            D.formatRaw(provenance.schema_version),
        ],
        ["Active definition", D.formatRaw(provenance.active_definition)],
        ["Session key format", D.formatRaw(provenance.session_key_format)],
      ]),
      el(
        "div",
        { class: "stack" },
        D.notice(
          "warning",
          "Historical simulated records — not live telemetry",
          el("p", null, D.formatRaw(notes.latest_record)),
          el("p", null, D.formatRaw(notes.labels)),
          el("p", null, D.formatRaw(notes.units))
        )
      )
    );

    host.replaceChildren(
      stats,
      machineSection,
      el("div", { class: "two-column" }, validationPanel, phasePanel),
      notesPanel
    );
  }

  async function renderOverview(context) {
    const params = context.params;
    const signal = context.signal;
    const isCurrent = context.isCurrent;
    const machineId = params.get("machine_id") || "";
    const header = D.buildPageHeader(
      "Overview",
      "Summary of historical simulated records and existing Phase 1–4 outputs. Not live telemetry."
    );
    app.replaceChildren(header, D.loadingPanel());

    let base;
    try {
      base = await D.fetchJson("/api/overview", { signal: signal });
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      app.replaceChildren(header, D.buildErrorPanel(error, { resetHref: "/overview" }));
      return;
    }
    if (!isCurrent()) return;

    const machines = Array.isArray(base.machines) ? base.machines : [];
    const options = [{ value: "", label: "All machines" }];
    for (const machine of machines) {
      options.push({
        value: machine.machine_id,
        label: D.formatRaw(machine.machine_id) + " · " + D.formatRaw(machine.machine_type),
      });
    }
    if (machineId && !options.some(function (option) { return String(option.value) === machineId; })) {
      options.push({ value: machineId, label: machineId + " (not in available data)" });
    }
    const filterBar = D.buildFilterBar(
      [
        D.selectControl(
          "overview-machine",
          "Machine",
          options,
          machineId,
          function (event) {
            D.navigate("/overview", { machine_id: event.target.value });
          }
        ),
      ],
      machineId ? D.resetLink("/overview") : null
    );
    const contentHost = el("div", { class: "stack" });
    app.replaceChildren(header, filterBar, contentHost);

    if (!machineId) {
      renderOverviewContent(contentHost, base);
      return;
    }

    contentHost.append(D.loadingPanel("Loading filtered historical simulated records…"));
    let filtered;
    try {
      filtered = await D.fetchJson(
        "/api/overview?machine_id=" + encodeURIComponent(machineId),
        { signal: signal }
      );
    } catch (error) {
      if (D.isAbort(error)) throw error;
      if (!isCurrent()) return;
      contentHost.replaceChildren(D.buildErrorPanel(error, { resetHref: "/overview" }));
      return;
    }
    if (!isCurrent()) return;
    renderOverviewContent(contentHost, filtered);
  }

  D.registerPage("overview", renderOverview);
})();
