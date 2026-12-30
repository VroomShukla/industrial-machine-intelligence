"""Dependency-free SVG figures for Phase 4 machine-learning comparison."""

from __future__ import annotations

from pathlib import Path

from .charts import (
    AXIS,
    GRID,
    INK,
    MUTED,
    Svg,
    _linear,
    _machine_color,
    _machine_label,
    _machine_short,
    _nice_ticks,
    _tick_format,
)

FONT = "Segoe UI, Arial, Helvetica, sans-serif"
METHOD_ORDER: tuple[str, ...] = (
    "global_zscore", "robust_mad", "rolling_robust",
    "pca_reconstruction", "isolation_forest", "knn_distance",
)
METHOD_LABELS: dict[str, str] = {
    "global_zscore": "Global z-score (P3)",
    "robust_mad": "Robust MAD (P3)",
    "rolling_robust": "Rolling robust (P3)",
    "pca_reconstruction": "PCA residual (ML)",
    "isolation_forest": "Isolation Forest (ML)",
    "knn_distance": "kNN distance (ML)",
}
METHOD_ROW_LABELS: dict[str, str] = {
    "global_zscore": "Global z-score — Phase 3",
    "robust_mad": "Robust median/MAD — Phase 3",
    "rolling_robust": "Rolling robust — Phase 3",
    "pca_reconstruction": "PCA residual — ML",
    "isolation_forest": "Isolation Forest — ML",
    "knn_distance": "kNN distance — ML",
}
METHOD_COLORS: dict[str, str] = {
    "global_zscore": "#64748b",
    "robust_mad": "#2563eb",
    "rolling_robust": "#0d9488",
    "pca_reconstruction": "#7c3aed",
    "isolation_forest": "#dc2626",
    "knn_distance": "#d97706",
}
METRICS: tuple[tuple[str, str, str], ...] = (
    ("precision", "Precision", "#2563eb"),
    ("recall", "Recall", "#0d9488"),
    ("f1_score", "F1", "#7c3aed"),
    ("false_positive_rate", "FPR", "#dc2626"),
    ("event_recall", "Event recall", "#d97706"),
)
FAULT_SHORT: dict[str, str] = {
    "increased_vibration": "inc. vibration",
    "temperature_anomaly": "temp. anomaly",
    "increased_current": "inc. current",
    "multi_sensor_fault": "multi-sensor",
}


def _header(svg: Svg, title: str, subtitle: str) -> None:
    svg.text(28, 30, title, size=17, weight="bold")
    svg.text(28, 50, subtitle, size=11, fill=MUTED)


def _footer(svg: Svg, lines: tuple[str, ...], top: float) -> None:
    for index, line in enumerate(lines):
        svg.text(28, top + index * 16, line, size=10, fill=MUTED)


def _fmt_optional(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _blend(light: tuple[int, int, int], dark: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    rgb = tuple(round(light[i] + (dark[i] - light[i]) * t) for i in range(3))
    return "#%02x%02x%02x" % rgb


def render_comparison_metrics(summary: dict[str, object]) -> str:
    """Figure 1: six-method comparison grid for each simulated machine."""
    rows: list[dict[str, object]] = summary["comparison_metrics"]  # type: ignore[assignment]
    split_machines: dict[str, dict[str, object]] = summary["split"]["machines"]  # type: ignore[index,assignment]
    machine_ids = list(split_machines)
    width = 1480
    block_h = 6 * 40 + 28
    height = max(650, 150 + len(machine_ids) * (block_h + 16) + 36)
    title = "Phase 4 Figure 1. Phase 3 baselines and Phase 4 ML metrics by simulated machine"
    description = (
        "Grid of row-level precision, recall, F1, false-positive rate, and event recall for "
        "three Phase 3 baselines and three Phase 4 ML methods on each simulated machine at the "
        "5% training alarm budget."
    )
    svg = Svg(width, height, title, description)
    _header(
        svg,
        title,
        "Primary operating point: 95th percentile of training scores (5% training alarm budget). "
        "Evaluation sessions only; bars use a 0-1 scale.",
    )
    by_key = {
        (str(row["machine_id"]), str(row["method"])): row
        for row in rows
        if abs(float(row["train_alarm_rate"]) - 0.05) < 1e-12
    }
    left, right = 316, 1452
    gap_x = 10
    cell_w = (right - left - gap_x * (len(METRICS) - 1)) / len(METRICS)
    header_y = 118
    for column, (_key, label, color) in enumerate(METRICS):
        cell_x = left + column * (cell_w + gap_x)
        svg.rect(cell_x, 88, 10, 10, fill=color, rx=2)
        svg.text(cell_x + 15, 98, label, size=10.5, weight="bold")
    svg.text(right, header_y + 8, "values are 0 to 1; lower FPR is better", size=9, fill=MUTED, anchor="end")

    cursor = 132.0
    for machine_id in machine_ids:
        machine_info = split_machines[machine_id]
        machine_type = str(machine_info.get("machine_type", ""))
        color = _machine_color(machine_type)
        svg.rect(28, cursor - 11, 11, 11, fill=color, rx=2)
        svg.text(45, cursor - 1,
                 f"{_machine_label(machine_id, machine_type)} — 5% training budget",
                 size=12, weight="bold")
        cursor += 24
        for method in METHOD_ORDER:
            row = by_key.get((machine_id, method))
            row_y = cursor
            is_ml = method not in ("global_zscore", "robust_mad", "rolling_robust")
            svg.text(left - 10, row_y + 22, METHOD_ROW_LABELS[method], size=10.5,
                     anchor="end", weight="bold" if is_ml else "normal")
            if row is None:
                svg.text(left + 8, row_y + 22, "no result", size=9, fill=MUTED)
                cursor += 40
                continue
            for column, (key, label, metric_color) in enumerate(METRICS):
                cell_x = left + column * (cell_w + gap_x)
                value = row.get(key)
                events = row
                tooltip = (
                    f"{machine_id} / {method} / {label}: {_fmt_optional(value, 4)}; "
                    f"flagged rows {row.get('flagged_record_count')}, "
                    f"TP {row.get('true_positive')}, FP {row.get('false_positive')}, "
                    f"events {events.get('detected_events')}/{events.get('eval_event_count')}, "
                    f"FP episodes {row.get('false_positive_episodes')}"
                )
                svg.rect(cell_x, row_y, cell_w, 34, fill="#f8fafc", stroke="#e2e8f0",
                         rx=3, tooltip=tooltip)
                svg.text(cell_x + cell_w - 8, row_y + 14, _fmt_optional(value, 3),
                         size=9.5, fill=INK, anchor="end")
                svg.rect(cell_x + 8, row_y + 21, cell_w - 16, 7, fill="#e2e8f0", rx=2)
                if value is not None:
                    numeric = max(0.0, min(1.0, float(value)))
                    bar_width = max(0.6, numeric * (cell_w - 16))
                    svg.rect(cell_x + 8, row_y + 21, bar_width, 7,
                             fill=metric_color, rx=2, opacity=0.92)
            cursor += 40
        cursor += 16
    _footer(svg, (
        "Bars use a 0-1 scale. FPR is over all non-active evaluation rows. Event recall uses any one flagged event sample (15 evaluation events: 7 lathe, 8 router).",
        "P3 = unchanged Phase 3 reference; ML = Phase 4. Models and thresholds use training sessions only; labels do not enter features, fitting, or thresholds. Data is simulated (seed 42).",
    ), height - 48)
    return svg.render()


def render_event_detection(summary: dict[str, object]) -> str:
    """Figure 2: flagged share of each evaluation event for all six methods."""
    rows: list[dict[str, object]] = summary["comparison_per_event_detection"]  # type: ignore[assignment]
    split_machines: dict[str, dict[str, object]] = summary["split"]["machines"]  # type: ignore[index,assignment]
    machine_ids = list(split_machines)
    width = 1480
    title = "Phase 4 Figure 2. Evaluation event detection by method and fault type"
    description = (
        "Heatmap of the share of samples flagged inside each evaluation event for three unchanged "
        "Phase 3 baselines and three Phase 4 ML methods on each simulated machine."
    )
    event_keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (str(row["machine_id"]), str(row["event_id"]))
        if key not in seen:
            seen.add(key)
            event_keys.append(key)
    event_keys.sort(key=lambda key: (machine_ids.index(key[0]) if key[0] in machine_ids else 99, key[1]))
    if not event_keys:
        height = 420
        svg = Svg(width, height, title, description)
        _header(svg, title, "No active evaluation events are present in this training/evaluation split.")
        svg.text(width / 2, height / 2, "No evaluation events to display", size=16,
                 fill=MUTED, anchor="middle")
        _footer(svg, (
            "The split is chronological by session per machine and is identical to Phase 3.",
            "Synthetic labels do not enter features, fitting, or thresholds. Data is simulated (seed 42).",
        ), height - 48)
        return svg.render()

    rows_by_key = {
        (str(row["method"]), str(row["machine_id"]), str(row["event_id"])): row
        for row in rows
    }
    header_h = 108
    group_header_h = 26
    group_gap = 16
    row_h = 32
    total_events = len(event_keys)
    height = header_h + total_events * row_h + len(machine_ids) * group_header_h + (len(machine_ids) - 1) * group_gap + 84
    left = 336
    col_gap = 8
    col_w = (1454 - left - col_gap * (len(METHOD_ORDER) - 1)) / len(METHOD_ORDER)
    svg = Svg(width, height, title, description)
    _header(
        svg,
        title,
        "Each cell is the share of an event's samples flagged by a method; a dark cell means many flagged samples. Evaluation events only.",
    )
    eval_counts = ", ".join(
        f"{sum(1 for key in event_keys if key[0] == machine_id)} {_machine_short(str(split_machines[machine_id].get('machine_type', ''))).replace('Simulated ', '')}"
        for machine_id in machine_ids
    )
    total_all_events = sum(
        int(info.get("train_event_count", 0)) + int(info.get("eval_event_count", 0))
        for info in split_machines.values()
    )
    svg.text(
        28, 82,
        f"Evaluation events: {total_events} of {total_all_events} distinct events across simulated machines ({eval_counts}). "
        "Any flagged event sample counts as detection.",
        size=10, fill=MUTED,
    )
    for column, method in enumerate(METHOD_ORDER):
        col_x = left + column * (col_w + col_gap)
        svg.text(col_x + col_w / 2, 101, METHOD_LABELS[method], size=8.8,
                 anchor="middle", weight="bold")
    cursor = header_h + 8
    for machine_id in machine_ids:
        machine_events = [key for key in event_keys if key[0] == machine_id]
        machine_info = split_machines.get(machine_id, {})
        machine_type = str(machine_info.get("machine_type", "")) if isinstance(machine_info, dict) else ""
        color = _machine_color(machine_type)
        svg.rect(28, cursor, 11, 11, fill=color, rx=2)
        svg.text(
            45, cursor + 10,
            f"{_machine_short(machine_type)} ({machine_id}) — {len(machine_events)} evaluation events",
            size=11.5, weight="bold",
        )
        cursor += group_header_h
        for _mid, event_id in machine_events:
            first = rows_by_key.get((METHOD_ORDER[0], machine_id, event_id))
            if first is None:
                continue
            fault_type = str(first["fault_type"])
            overlap_note = " *" if int(first["overlap_sample_count"]) > 0 else ""
            svg.rect(28, cursor + 8, 9, 9, fill=_fault_color(fault_type), rx=2)
            svg.text(
                43, cursor + 17,
                f"S{first['session_id']}  {event_id.rsplit('-', 1)[-1]}  "
                f"{FAULT_SHORT.get(fault_type, fault_type)}{overlap_note}  "
                f"({first['sample_count']} samples)",
                size=9.5,
            )
            for column, method in enumerate(METHOD_ORDER):
                row = rows_by_key.get((method, machine_id, event_id))
                col_x = left + column * (col_w + col_gap)
                if row is None:
                    svg.rect(col_x, cursor + 4, col_w, 23, fill="#f1f5f9", rx=3)
                    svg.text(col_x + col_w / 2, cursor + 19, "n/a", size=9, fill=MUTED, anchor="middle")
                    continue
                pct = float(row["flagged_event_sample_percentage"] or 0.0)
                detected = bool(row["detected"])
                if detected:
                    fill = _blend((219, 234, 254), (30, 64, 175), min(1.0, pct / 80.0))
                    text_fill = "#ffffff" if pct >= 42.0 else INK
                    label = f"detected  {pct:.1f}%"
                else:
                    fill = "#f1f5f9"
                    text_fill = MUTED
                    label = "missed  (0%)"
                latency = row["detection_latency_seconds"]
                tooltip = (
                    f"{method} / {event_id} ({fault_type}): detected={detected}, "
                    f"flagged samples {row['flagged_event_samples']}/{row['sample_count']} "
                    f"({pct:.1f}%), latency {('n/a' if latency is None else str(latency) + ' s')}"
                )
                svg.rect(col_x, cursor + 4, col_w, 23, fill=fill, rx=3, tooltip=tooltip)
                svg.text(col_x + col_w / 2, cursor + 19, label, size=9,
                         fill=text_fill, anchor="middle", weight="bold" if detected else "normal")
            cursor += row_h
        cursor += group_gap
    footer_top = height - 46
    svg.text(
        28, cursor + 4,
        "* marks events with overlap rows (active_event_count = 2); all their flagged samples count for the event.",
        size=9.5, fill=MUTED,
    )
    _footer(svg, (
        "P3 = unchanged Phase 3 reference; ML = Phase 4. Per-event counts, flagged sample shares, and latency are in comparison_per_event_detection.csv.",
        "Synthetic labels do not enter features, fitting, or thresholds; annotations are not confirmed physical faults. Data is simulated (seed 42).",
    ), footer_top)
    return svg.render()


def _fault_color(fault_type: str) -> str:
    return {
        "increased_vibration": "#e11d48",
        "temperature_anomaly": "#ea580c",
        "increased_current": "#7c3aed",
        "multi_sensor_fault": "#0f766e",
    }.get(fault_type, "#64748b")


def _axis_ticks(hi: float, target: int = 5) -> list[float]:
    ticks = _nice_ticks(0.0, hi, target)
    if not ticks:
        return [0.0, hi]
    if len(ticks) == 1:
        ticks.append(hi)
    return ticks


def render_threshold_sensitivity(summary: dict[str, object]) -> str:
    """Figure 3: event recall against row FPR across the four training budgets."""
    rows: list[dict[str, object]] = summary["comparison_threshold_sensitivity"]  # type: ignore[assignment]
    split_machines: dict[str, dict[str, object]] = summary["split"]["machines"]  # type: ignore[index,assignment]
    machine_ids = list(split_machines)
    width, height = 1480, 670
    title = "Phase 4 Figure 3. Threshold sensitivity: event recall vs row FPR"
    description = (
        "Four training alarm budgets (1%, 2%, 5%, 10%) plotted as event recall against row-level "
        "false-positive rate for three Phase 3 baselines and three Phase 4 ML methods on each "
        "simulated machine."
    )
    svg = Svg(width, height, title, description)
    _header(
        svg,
        title,
        "Each line joins the four training-only thresholds in budget order (1%, 2%, 5%, 10%). "
        "P3 lines are dashed; ML lines are solid.",
    )
    legend_x = 28.0
    for method in METHOD_ORDER:
        color = METHOD_COLORS[method]
        dash = "5 4" if method in ("global_zscore", "robust_mad", "rolling_robust") else None
        svg.line(legend_x, 80, legend_x + 26, 80, stroke=color, width=2.0, dash=dash)
        svg.rect(legend_x + 9, 76, 8, 8, fill=color, rx=1.5)
        svg.text(legend_x + 32, 84, METHOD_LABELS[method], size=9.5)
        legend_x += 238
    by_machine_method: dict[tuple[str, str], list[dict[str, object]]] = {}
    max_fpr = 0.0
    for row in rows:
        machine_id = str(row["machine_id"])
        method = str(row["method"])
        by_machine_method.setdefault((machine_id, method), []).append(row)
        fpr = row["false_positive_rate"]
        if fpr is not None:
            max_fpr = max(max_fpr, float(fpr))
    x_limit = max(0.01, max_fpr * 1.12)
    x_ticks = _axis_ticks(x_limit, 5)
    x_max = max(x_limit, x_ticks[-1])
    x_ticks, x_decimals = _tick_format(x_ticks, 5)
    y_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    left, right, top, bottom = 78, 34, 164, 536
    gap = 96
    panel_w = (width - left - right - gap * (len(machine_ids) - 1)) / max(1, len(machine_ids))
    for panel_index, machine_id in enumerate(machine_ids):
        panel_left = left + panel_index * (panel_w + gap)
        panel_info = split_machines[machine_id]
        machine_type = str(panel_info.get("machine_type", ""))
        color = _machine_color(machine_type)
        x_scale = _linear(0.0, x_max, panel_left, panel_left + panel_w)
        y_scale = _linear(0.0, 1.0, bottom, top)
        svg.rect(panel_left, top - 44, 11, 11, fill=color, rx=2)
        svg.text(
            panel_left + 17, top - 34,
            f"{_machine_short(machine_type)} — {len([1 for key in by_machine_method if key[0] == machine_id])} methods",
            size=11.5, weight="bold",
        )
        for tick in y_ticks:
            y = y_scale(tick)
            svg.line(panel_left, y, panel_left + panel_w, y, stroke=GRID, width=1.0)
            svg.text(panel_left - 8, y + 3, f"{tick:.2f}", size=8.5, fill=MUTED, anchor="end")
        for tick in x_ticks:
            x = x_scale(float(tick))
            svg.line(x, top, x, bottom, stroke=GRID, width=1.0)
            svg.line(x, bottom, x, bottom + 4, stroke=AXIS, width=1.0)
            svg.text(x, bottom + 15, f"{float(tick):.{x_decimals}f}", size=8.5,
                     fill=MUTED, anchor="middle")
        svg.line(panel_left, bottom, panel_left + panel_w, bottom, stroke=AXIS, width=1.0)
        svg.line(panel_left, top, panel_left, bottom, stroke=AXIS, width=1.0)
        svg.text(panel_left + panel_w / 2, bottom + 33, "Row false-positive rate (evaluation rows)",
                 size=10, fill=MUTED, anchor="middle")
        svg.text(panel_left - 50, (top + bottom) / 2, "Event recall", size=10, fill=MUTED,
                 anchor="middle", rotate=-90)
        drawn = 0
        for method in METHOD_ORDER:
            method_rows = sorted(
                by_machine_method.get((machine_id, method), []),
                key=lambda row: float(row["train_alarm_rate"]),
            )
            points: list[tuple[float, float, dict[str, object]]] = []
            for row in method_rows:
                fpr = row["false_positive_rate"]
                recall = row["event_recall"]
                if fpr is None or recall is None:
                    continue
                points.append((float(fpr), float(recall), row))
            if not points:
                continue
            drawn += len(points)
            line_color = METHOD_COLORS[method]
            dash = "5 4" if method in ("global_zscore", "robust_mad", "rolling_robust") else None
            for (x0, y0, _r0), (x1, y1, _r1) in zip(points, points[1:]):
                svg.line(x_scale(x0), y_scale(y0), x_scale(x1), y_scale(y1),
                         stroke=line_color, width=1.8, dash=dash, opacity=0.9)
            for fpr, recall, row in points:
                x = x_scale(fpr)
                y = y_scale(recall)
                budget = 100.0 * float(row["train_alarm_rate"])
                tooltip = (
                    f"{machine_id} / {method} / {budget:.0f}% budget: "
                    f"FPR {fpr:.4f}, event recall {recall:.3f}, F1 {_fmt_optional(row['f1_score'], 3)}, "
                    f"events {row['detected_events']}/{panel_info.get('eval_event_count')}, "
                    f"FP episodes {row['false_positive_episodes']}"
                )
                svg.rect(x - 4, y - 4, 8, 8, fill=line_color, stroke="#ffffff",
                         stroke_width=0.8, rx=1.5, tooltip=tooltip)
        if drawn == 0:
            svg.text(panel_left + panel_w / 2, (top + bottom) / 2,
                     "No evaluation events available", size=13, fill=MUTED, anchor="middle")
    _footer(svg, (
        "Each point is one training alarm budget (1%, 2%, 5%, 10%); thresholds use training scores only. Shared x-axis. Higher event recall and lower FPR are better.",
        "P3 = unchanged Phase 3 reference; ML = Phase 4. Labels do not enter features, fitting, or thresholds. No real machine claim is made. Data is simulated (seed 42).",
    ), height - 48)
    return svg.render()


ML_FIGURES: tuple[tuple[str, object], ...] = (
    ("phase4_comparison_metrics.svg", render_comparison_metrics),
    ("phase4_event_detection.svg", render_event_detection),
    ("phase4_threshold_sensitivity.svg", render_threshold_sensitivity),
)


def write_ml_figures(summary: dict[str, object], figures_dir: str | Path) -> list[Path]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, renderer in ML_FIGURES:
        path = figures_dir / filename
        path.write_text(renderer(summary), encoding="utf-8", newline="\n")  # type: ignore[operator]
        written.append(path)
    return written
