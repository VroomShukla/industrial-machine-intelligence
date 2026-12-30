"""Dependency-free SVG figures for Phase 2 (Python standard library only).

Each renderer takes the Phase 2 summary dictionary and returns a complete SVG
document as text. Output is deterministic: no run timestamps are included.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

from .schema import FAULT_TYPES, SENSOR_COLUMNS

INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
AXIS = "#9ca3af"
PANEL_BG = "#ffffff"
NORMAL_COLOR = "#64748b"
REGIME_COLOR = "#0d9488"
LATHE_COLOR = "#2563eb"
ROUTER_COLOR = "#d97706"
FAULT_COLORS = {
    "increased_vibration": "#e11d48",
    "temperature_anomaly": "#ea580c",
    "increased_current": "#7c3aed",
    "multi_sensor_fault": "#0f766e",
}
FAULT_LABELS = {
    "increased_vibration": "inc. vibration",
    "temperature_anomaly": "temp. anomaly",
    "increased_current": "inc. current",
    "multi_sensor_fault": "multi-sensor",
}
MACHINE_LABELS = {
    "hardinge_lathe": "Simulated lathe",
    "shopsabre_router": "Simulated router",
}
FONT_FAMILY = "Segoe UI, Arial, Helvetica, sans-serif"


def _f(value: float) -> str:
    return f"{value:.2f}"


def _linear(d0: float, d1: float, r0: float, r1: float):
    if d1 == d0:
        middle = (r0 + r1) / 2.0
        return lambda _value: middle
    return lambda value: r0 + (value - d0) * (r1 - r0) / (d1 - d0)


def _nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw_step = (hi - lo) / max(target, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw_step))
    residual = raw_step / magnitude
    if residual <= 1.0:
        step = 1.0 * magnitude
    elif residual <= 2.0:
        step = 2.0 * magnitude
    elif residual <= 5.0:
        step = 5.0 * magnitude
    else:
        step = 10.0 * magnitude
    start = math.ceil(lo / step) * step
    ticks: list[float] = []
    value = start
    while value <= hi + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _tick_decimals(step: float) -> int:
    if step <= 0:
        return 0
    return max(0, min(6, -int(math.floor(math.log10(step)))))


def _tick_format(ticks: list[float], target: int = 5) -> tuple[list[float], int]:
    if len(ticks) < 2:
        return ticks, 2
    step = ticks[-1] - ticks[-2]
    decimals = _tick_decimals(step)
    return ticks, decimals


def _format_ticks(ticks: list[float], decimals: int) -> list[str]:
    return [f"{tick:.{decimals}f}" for tick in ticks]


def _compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 10000:
        return f"{value:,.0f}"
    if magnitude >= 1000:
        return f"{value:,.1f}"
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 10:
        return f"{value:.2f}"
    if magnitude >= 1:
        return f"{value:.3f}"
    if value == 0:
        return "0"
    return f"{value:.4f}"


def _machine_color(machine_type: str) -> str:
    if machine_type == "hardinge_lathe":
        return LATHE_COLOR
    if machine_type == "shopsabre_router":
        return ROUTER_COLOR
    return "#334155"


def _machine_label(machine_id: str, machine_type: str) -> str:
    return f"{MACHINE_LABELS.get(machine_type, machine_id)} ({machine_id})"


def _machine_short(machine_type: str) -> str:
    return MACHINE_LABELS.get(machine_type, machine_type)


def _time_of_day_seconds(timestamp: str) -> int:
    clock = timestamp.split(" ")[1]
    hours, minutes, seconds = clock.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(float(seconds))


class Svg:
    def __init__(self, width: int, height: int, title: str, description: str):
        self.width = width
        self.height = height
        self._title = title
        self._description = description
        self._parts: list[str] = []

    def add(self, fragment: str) -> None:
        self._parts.append(fragment)

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "none", stroke: str = "none",
             stroke_width: float = 1.0, rx: float = 0.0, opacity: float = 1.0,
             tooltip: str | None = None) -> None:
        attrs = [
            f'x="{_f(x)}"', f'y="{_f(y)}"', f'width="{_f(max(w, 0.0))}"',
            f'height="{_f(max(h, 0.0))}"', f'fill="{fill}"',
        ]
        if stroke != "none":
            attrs.extend([f'stroke="{stroke}"', f'stroke-width="{_f(stroke_width)}"'])
        if rx:
            attrs.append(f'rx="{_f(rx)}"')
        if opacity != 1.0:
            attrs.append(f'opacity="{_f(opacity)}"')
        element = f'<rect {" ".join(attrs)}/>'
        if tooltip:
            element = f"<g><title>{escape(tooltip)}</title>{element}</g>"
        self._parts.append(element)

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = GRID,
             width: float = 1.0, dash: str | None = None, opacity: float = 1.0,
             linecap: str | None = None) -> None:
        attrs = [
            f'x1="{_f(x1)}"', f'y1="{_f(y1)}"', f'x2="{_f(x2)}"', f'y2="{_f(y2)}"',
            f'stroke="{stroke}"', f'stroke-width="{_f(width)}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity != 1.0:
            attrs.append(f'opacity="{_f(opacity)}"')
        if linecap:
            attrs.append(f'stroke-linecap="{linecap}"')
        self._parts.append(f'<line {" ".join(attrs)}/>')

    def text(self, x: float, y: float, text: object, size: float = 11.0, fill: str = INK,
             anchor: str = "start", weight: str = "normal", rotate: float | None = None,
             opacity: float = 1.0) -> None:
        attrs = [f'x="{_f(x)}"', f'y="{_f(y)}"', f'font-size="{_f(size)}"', f'fill="{fill}"']
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if weight != "normal":
            attrs.append(f'font-weight="{weight}"')
        if opacity != 1.0:
            attrs.append(f'opacity="{_f(opacity)}"')
        if rotate is not None:
            attrs.append(f'transform="rotate({_f(rotate)} {_f(x)} {_f(y)})"')
        self._parts.append(f'<text {" ".join(attrs)}>{escape(str(text))}</text>')

    def circle(self, cx: float, cy: float, r: float, fill: str, stroke: str = "none",
               stroke_width: float = 1.0, opacity: float = 1.0) -> None:
        attrs = [f'cx="{_f(cx)}"', f'cy="{_f(cy)}"', f'r="{_f(r)}"', f'fill="{fill}"']
        if stroke != "none":
            attrs.extend([f'stroke="{stroke}"', f'stroke-width="{_f(stroke_width)}"'])
        if opacity != 1.0:
            attrs.append(f'opacity="{_f(opacity)}"')
        self._parts.append(f'<circle {" ".join(attrs)}/>')

    def render(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" role="img">\n'
            f"<title>{escape(self._title)}</title>\n"
            f"<desc>{escape(self._description)}</desc>\n"
            f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#ffffff"/>\n'
            f'<g font-family="{FONT_FAMILY}">\n'
            + "\n".join(self._parts)
            + "\n</g>\n</svg>\n"
        )


def _header(svg: Svg, title: str, subtitle: str) -> None:
    svg.text(28, 30, title, size=17, weight="bold")
    svg.text(28, 50, subtitle, size=11, fill=MUTED)


def _footer(svg: Svg, lines: tuple[str, ...], top: float) -> None:
    for index, line in enumerate(lines):
        svg.text(28, top + index * 16, line, size=10, fill=MUTED)


def _draw_x_axis(svg: Svg, plot: tuple[float, float, float, float], ticks: list[float],
                 scale, decimals: int, title: str | None = None, labels: list[str] | None = None) -> None:
    left, top, width, height = plot
    bottom = top + height
    svg.line(left, bottom, left + width, bottom, stroke=AXIS, width=1.0)
    for index, tick in enumerate(ticks):
        x = scale(tick)
        svg.line(x, bottom, x, bottom + 4, stroke=AXIS, width=1.0)
        label = labels[index] if labels is not None else f"{tick:.{decimals}f}"
        svg.text(x, bottom + 15, label, size=8.5, fill=MUTED, anchor="middle")
    if title:
        svg.text(left + width / 2, bottom + 31, title, size=10, fill=MUTED, anchor="middle")


def _draw_y_axis(svg: Svg, plot: tuple[float, float, float, float], ticks: list[float],
                 scale, decimals: int, grid: bool = True, labels: bool = True,
                 title: str | None = None) -> None:
    left, top, width, height = plot
    for tick in ticks:
        y = scale(tick)
        if grid:
            svg.line(left, y, left + width, y, stroke=GRID, width=1.0)
        if labels:
            svg.text(left - 7, y + 3, f"{tick:.{decimals}f}", size=8.5, fill=MUTED, anchor="end")
    svg.line(left, top, left, top + height, stroke=AXIS, width=1.0)
    if title:
        svg.text(left - 50, top + height / 2, title, size=10, fill=MUTED, anchor="middle", rotate=-90)


# ---------------------------------------------------------------------------
# Figure 1: sensor distributions (histograms by machine)
# ---------------------------------------------------------------------------

def render_sensor_distributions(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    machine_ids = list(machines)
    width, height = 1400, 700
    title = "Figure 1. Sensor distributions by simulated machine (all samples)"
    description = (
        "Histograms of the five sensor columns for the simulated lathe and simulated router, "
        "all samples included. Data is simulated."
    )
    svg = Svg(width, height, title, description)
    _header(svg, title, "30 equal-width bins per panel; all samples are included, including flagged unusual values. Units are not documented.", )
    for index, machine_id in enumerate(machine_ids):
        color = _machine_color(str(machines[machine_id]["machine_type"]))
        x = 28 + index * 360
        svg.rect(x, 66, 12, 12, fill=color, rx=2, opacity=0.85)
        svg.text(x + 18, 76, _machine_label(machine_id, str(machines[machine_id]["machine_type"])), size=11)

    left, top, right, bottom = 74, 112, 28, 84
    gap_x, gap_y = 22, 40
    columns, rows = len(SENSOR_COLUMNS), len(machine_ids)
    panel_w = (width - left - right - gap_x * (columns - 1)) / columns
    panel_h = (height - top - bottom - gap_y) / rows

    y_max_by_sensor: dict[str, float] = {}
    for sensor in SENSOR_COLUMNS:
        peak = max(
            max(machines[machine_id]["histograms"][sensor]["percent"])  # type: ignore[index]
            for machine_id in machine_ids
        )
        y_max_by_sensor[sensor] = peak * 1.12 if peak > 0 else 1.0

    for row_index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        color = _machine_color(str(info["machine_type"]))
        row_top = top + row_index * (panel_h + gap_y)
        svg.text(22, row_top + panel_h / 2, _machine_short(str(info["machine_type"])), size=11,
                 fill=color, anchor="middle", weight="bold", rotate=-90)
        for column_index, sensor in enumerate(SENSOR_COLUMNS):
            panel_left = left + column_index * (panel_w + gap_x)
            plot = (panel_left, row_top, panel_w, panel_h)
            hist = info["histograms"][sensor]  # type: ignore[index]
            edges = hist["bin_edges"]
            percent = hist["percent"]
            stats_all = info["sensor_summary"]["all"][sensor]  # type: ignore[index]
            if column_index == 0 or row_index == 0:
                pass
            x_lo, x_hi = edges[0], edges[-1]
            x_scale = _linear(x_lo, x_hi, panel_left, panel_left + panel_w)
            y_max = y_max_by_sensor[sensor]
            y_scale = _linear(0.0, y_max, row_top + panel_h, row_top)
            x_ticks = _nice_ticks(x_lo, x_hi, 3)
            x_ticks, x_decimals = _tick_format(x_ticks, 3)
            y_ticks = _nice_ticks(0.0, y_max, 4)
            y_ticks, y_decimals = _tick_format(y_ticks, 4)
            if row_index == 0:
                svg.text(panel_left + panel_w / 2, top - 14, sensor, size=11, weight="bold", anchor="middle")
            _draw_y_axis(svg, plot, y_ticks, y_scale, y_decimals, grid=True, labels=column_index == 0)
            for i, value in enumerate(percent):
                x0 = x_scale(edges[i])
                x1 = x_scale(edges[i + 1])
                y = y_scale(value)
                svg.rect(x0 + 0.4, y, max(x1 - x0 - 0.8, 0.6), row_top + panel_h - y,
                         fill=color, opacity=0.78)
            svg.line(x_scale(stats_all["median"]), row_top, x_scale(stats_all["median"]), row_top + panel_h,
                     stroke=INK, width=1.0, dash="3 3", opacity=0.75)
            svg.text(panel_left + panel_w - 4, row_top + 13, f"median {_compact(stats_all['median'])}",
                     size=9, fill=color, anchor="end")
            svg.line(panel_left, row_top + panel_h, panel_left + panel_w, row_top + panel_h, stroke=AXIS, width=1.0)
            if row_index == rows - 1:
                for tick, label in zip(x_ticks, _format_ticks(x_ticks, x_decimals)):
                    x = x_scale(tick)
                    svg.line(x, row_top + panel_h, x, row_top + panel_h + 4, stroke=AXIS, width=1.0)
                    svg.text(x, row_top + panel_h + 15, label, size=8, fill=MUTED, anchor="middle")
    _footer(svg, (
        "Bars show the share of each machine's 12,000 samples per bin. Within a sensor column the two machines share one x-axis range; axis ranges differ between sensors.",
        "Unusual values (319 operating_load > 1.0; 4 vibration = 0) are included. Sensor units and valid ranges are not documented. Data is simulated (seed 42).",
    ), height - 46)
    return svg.render()


# ---------------------------------------------------------------------------
# Figure 2: session overview
# ---------------------------------------------------------------------------

def render_session_overview(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    sessions: list[dict[str, object]] = summary["sessions"]  # type: ignore[assignment]
    machine_ids = list(machines)
    width, height = 1400, 770
    title = "Figure 2. Session sizes and active samples by simulated machine"
    description = "Bars per session show total 1 Hz samples and active samples for each simulated machine. Data is simulated."
    svg = Svg(width, height, title, description)
    _header(svg, title, "Each bar is one 1 Hz session, ordered by session_id on a separate categorical axis per machine. Sessions are never joined across gaps.")
    svg.rect(28, 66, 12, 12, fill="#e5e7eb", rx=2)
    svg.text(46, 76, "All samples in the session (sample_count)", size=10.5)
    svg.rect(300, 66, 12, 12, fill=INK, rx=2, opacity=0.65)
    svg.text(318, 76, "Active samples (active_event_count > 0), in the machine colour", size=10.5)

    left, top, right, bottom = 74, 132, 28, 104
    gap = 66
    panel_h = (height - top - bottom - gap) / len(machine_ids)
    max_count_by_machine = {
        machine_id: max(
            int(s["sample_count"]) for s in sessions if s["machine_id"] == machine_id
        )
        for machine_id in machine_ids
    }
    for index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        color = _machine_color(str(info["machine_type"]))
        machine_sessions = sorted(
            (s for s in sessions if s["machine_id"] == machine_id), key=lambda s: int(s["session_id"])
        )
        panel_top = top + index * (panel_h + gap)
        plot = (left, panel_top, width - left - right, panel_h)
        session_summary = info["session_summary"]  # type: ignore[index]
        eventful = int(session_summary["sessions_with_events"])
        svg.rect(left, panel_top - 26, 11, 11, fill=color, rx=2)
        svg.text(left + 17, panel_top - 16,
                 f"{_machine_label(machine_id, str(info['machine_type']))} — {len(machine_sessions)} sessions, {eventful} with events",
                 size=12, weight="bold")
        y_max = max_count_by_machine[machine_id] * 1.08
        y_scale = _linear(0.0, y_max, panel_top + panel_h, panel_top)
        y_ticks = _nice_ticks(0.0, y_max, 4)
        y_ticks, y_decimals = _tick_format(y_ticks, 4)
        _draw_y_axis(svg, plot, y_ticks, y_scale, y_decimals, grid=True, labels=True)
        svg.text(22, panel_top + panel_h / 2, "Samples per session (1 Hz)", size=10, fill=MUTED,
                 anchor="middle", rotate=-90)
        n_sessions = len(machine_sessions)
        slot = (width - left - right) / n_sessions
        bar_w = min(slot - 3.0, 24.0)
        for i, session in enumerate(machine_sessions):
            center = left + (i + 0.5) * slot
            total = int(session["sample_count"])
            active = int(session["active_sample_count"])
            svg.rect(center - bar_w / 2, y_scale(total), bar_w, panel_top + panel_h - y_scale(total),
                     fill="#e5e7eb", rx=1.5,
                     tooltip=(f"Session {session['session_key']}: {total} samples, {active} active "
                              f"({float(session['active_percentage']):.1f}%), "
                              f"{int(session['event_count'])} events"))
            if active > 0:
                svg.rect(center - bar_w / 2, y_scale(active), bar_w, panel_top + panel_h - y_scale(active),
                         fill=color, opacity=0.9, rx=1.5)
                svg.text(center, y_scale(total) - 4, f"{float(session['active_percentage']):.0f}%",
                         size=8, fill=INK, anchor="middle")
            svg.text(center, panel_top + panel_h + 13, str(session["session_id"]), size=8,
                     fill=MUTED, anchor="middle")
        svg.line(left, panel_top + panel_h, left + width - left - right, panel_top + panel_h,
                 stroke=AXIS, width=1.0)
        svg.text(left + (width - left - right) / 2, panel_top + panel_h + 29,
                 "session_id (restarts per machine)", size=10, fill=MUTED, anchor="middle")
    _footer(svg, (
        "Labels show the active percentage for sessions that contain events. The 57 sessions without events have 0 active samples and no event. Session duration is sample_count - 1 seconds.",
        "The shortest session is router session 42 (13 samples = 12 s). Gaps between sessions are not drawn because no rows exist in them. Data is simulated (seed 42).",
    ), height - 46)
    return svg.render()


# ---------------------------------------------------------------------------
# Figure 3: event timeline
# ---------------------------------------------------------------------------

def render_event_timeline(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    events: list[dict[str, object]] = summary["events"]  # type: ignore[assignment]
    sessions: list[dict[str, object]] = summary["sessions"]  # type: ignore[assignment]
    machine_ids = list(machines)
    sessions_by_key = {str(s["session_key"]): s for s in sessions}
    row_h, panel_header_h, panel_gap = 21, 30, 24
    width = 1400
    left_label, plot_left, plot_right = 252, 262, 1372
    max_duration = max(float(s["duration_seconds"]) for s in sessions)
    x_max = max(60.0, math.ceil(max_duration / 60.0) * 60.0)
    if x_max <= max_duration:
        x_max += 30.0
    events_by_machine = {
        machine_id: sorted(
            (e for e in events if e["machine_id"] == machine_id),
            key=lambda e: (int(e["session_id"]), int(e["start_timestamp_ns"]), str(e["event_id"])),
        )
        for machine_id in machine_ids
    }
    height = 92 + len(machine_ids) * panel_header_h + len(events) * row_h + (len(machine_ids) - 1) * panel_gap + 86
    title = "Figure 3. Event spans, durations, and overlaps within sessions"
    description = "One row per distinct event, positioned by seconds from the start of its own session. Dark underlines mark samples with two active events."
    svg = Svg(width, height, title, description)
    _header(svg, title, "Each row is one distinct event, grouped by machine and ordered by session. The x-axis is seconds from the start of that event's own session.")
    legend_x = 28.0
    for fault_type in FAULT_TYPES:
        svg.rect(legend_x, 65, 12, 11, fill=FAULT_COLORS[fault_type], rx=2)
        svg.text(legend_x + 17, 75, FAULT_LABELS[fault_type], size=10)
        legend_x += 148
    svg.line(legend_x + 6, 74, legend_x + 40, 74, stroke=INK, width=2.5, linecap="round")
    svg.text(legend_x + 46, 77, "overlap samples (2 active events)", size=10)
    svg.rect(legend_x + 240, 65, 30, 11, fill="#eef2f7", rx=2)
    svg.text(legend_x + 276, 75, "session extent", size=10)

    x_scale = _linear(0.0, x_max, plot_left, plot_right)
    x_ticks = [float(tick) for tick in range(0, int(x_max) + 1, 60)]
    panel_layout: list[tuple[str, float, float, float]] = []
    cursor = 90.0
    for machine_id in machine_ids:
        header_y = cursor + 16
        rows_top = cursor + panel_header_h
        rows_bottom = rows_top + len(events_by_machine[machine_id]) * row_h
        panel_layout.append((machine_id, header_y, rows_top, rows_bottom))
        cursor = rows_bottom + panel_gap
    plot_top = panel_layout[0][2]
    plot_bottom = panel_layout[-1][3]
    for tick in x_ticks:
        x = x_scale(tick)
        svg.line(x, plot_top, x, plot_bottom, stroke=GRID, width=1.0)
        svg.line(x, plot_bottom, x, plot_bottom + 4, stroke=AXIS, width=1.0)
        svg.text(x, plot_bottom + 17, f"{int(tick)} s", size=8.5, fill=MUTED, anchor="middle")
    svg.text((plot_left + plot_right) / 2, plot_bottom + 35,
             "Seconds from the start of the event's own session (sessions last 12-419 s)", size=10, fill=MUTED, anchor="middle")
    svg.line(plot_left, plot_bottom, plot_right, plot_bottom, stroke=AXIS, width=1.0)

    for machine_id, header_y, rows_top, _rows_bottom in panel_layout:
        info = machines[machine_id]
        color = _machine_color(str(info["machine_type"]))
        machine_events = events_by_machine[machine_id]
        svg.rect(28, header_y - 11, 11, 11, fill=color, rx=2)
        svg.text(45, header_y, f"{_machine_label(machine_id, str(info['machine_type']))} — {len(machine_events)} events",
                 size=12, weight="bold")
        for index, event in enumerate(machine_events):
            center = rows_top + index * row_h + row_h / 2
            session = sessions_by_key[str(event["session_key"])]
            svg.rect(28, center - 5, 10, 10, fill=FAULT_COLORS[str(event["fault_type"])], rx=2)
            event_number = str(event["event_id"]).rsplit("-", 1)[-1]
            svg.text(44, center + 3.5,
                     f"S{event['session_id']}  {event_number}  {FAULT_LABELS[str(event['fault_type'])]}",
                     size=9.5)
            svg.rect(x_scale(0.0), center - 5, x_scale(float(session["duration_seconds"])) - x_scale(0.0), 10,
                     fill="#eef2f7", rx=2)
            x0 = x_scale(float(event["start_offset_seconds"]))
            x1 = max(x_scale(float(event["end_offset_seconds"])), x0 + 2.0)
            tooltip = (
                f"{event['event_id']} ({event['fault_type']}): session {event['session_id']}, "
                f"{event['start_timestamp']} to {event['end_timestamp']}, {event['sample_count']} samples, "
                f"{event['overlap_sample_count']} overlap samples"
            )
            svg.rect(x0, center - 5, x1 - x0, 10, fill=FAULT_COLORS[str(event["fault_type"])],
                     rx=2, opacity=0.92, tooltip=tooltip)
            if event["overlap_sample_count"] and event["overlap_start_offset_seconds"] is not None:
                xo0 = x_scale(float(event["overlap_start_offset_seconds"]))
                xo1 = max(x_scale(float(event["overlap_end_offset_seconds"])), xo0 + 2.0)
                svg.line(xo0, center + 7.5, xo1, center + 7.5, stroke=INK, width=2.5, linecap="round")
    _footer(svg, (
        "Each bar runs from the first to the last event sample. The dark underline marks samples where two events are active together; four events are always overlapped (lathe EV007, EV009; router EV001, EV008).",
        "Light bands show the extent of the event's session. Events never cross a session boundary or timestamp gap. Data is simulated (seed 42).",
    ), height - 44)
    return svg.render()


# ---------------------------------------------------------------------------
# Figure 4: state sensor profiles (quantile ranges)
# ---------------------------------------------------------------------------

def render_state_profiles(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    machine_ids = list(machines)
    width, height = 1400, 730
    title = "Figure 4. Sensor value ranges by state and machine (median, IQR, p05-p95)"
    description = "Quantile ranges of each sensor for normal rows, normal_regime_change rows, and active rows on each simulated machine."
    svg = Svg(width, height, title, description)
    _header(svg, title, "Thin line = p05 to p95; thick line = p25 to p75 (IQR); dot = median. Normal = grey, regime change = teal, active = machine colour.")
    legend_y = 72
    svg.line(28, legend_y, 56, legend_y, stroke=NORMAL_COLOR, width=1.5)
    svg.line(38, legend_y, 46, legend_y, stroke=NORMAL_COLOR, width=6, linecap="round")
    svg.circle(42, legend_y, 3.5, fill="#ffffff", stroke=NORMAL_COLOR, stroke_width=2)
    svg.text(64, legend_y + 4, "normal (condition_label = normal)", size=10)
    svg.line(330, legend_y, 358, legend_y, stroke=REGIME_COLOR, width=1.5)
    svg.line(340, legend_y, 348, legend_y, stroke=REGIME_COLOR, width=6, linecap="round")
    svg.circle(344, legend_y, 3.5, fill="#ffffff", stroke=REGIME_COLOR, stroke_width=2)
    svg.text(366, legend_y + 4, "normal_regime_change (not active)", size=10)
    svg.line(620, legend_y, 648, legend_y, stroke=INK, width=1.5)
    svg.line(630, legend_y, 638, legend_y, stroke=INK, width=6, linecap="round")
    svg.circle(634, legend_y, 3.5, fill="#ffffff", stroke=INK, stroke_width=2)
    svg.text(656, legend_y + 4, "active (active_event_count > 0), in the machine colour", size=10)

    left, top, right, bottom = 112, 132, 28, 74
    gap_x, gap_y = 20, 44
    columns, rows = len(SENSOR_COLUMNS), len(machine_ids)
    panel_w = (width - left - right - gap_x * (columns - 1)) / columns
    panel_h = (height - top - bottom - gap_y) / rows
    categories = (
        ("normal", "normal", NORMAL_COLOR),
        ("normal_regime_change", "regime change", REGIME_COLOR),
        ("active", "active", None),
    )
    for row_index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        machine_color = _machine_color(str(info["machine_type"]))
        row_top = top + row_index * (panel_h + gap_y)
        svg.text(24, row_top + panel_h / 2, _machine_short(str(info["machine_type"])), size=11,
                 fill=machine_color, anchor="middle", weight="bold", rotate=-90)
        for column_index, sensor in enumerate(SENSOR_COLUMNS):
            panel_left = left + column_index * (panel_w + gap_x)
            plot = (panel_left, row_top, panel_w, panel_h)
            group_stats = info["sensor_summary"]  # type: ignore[index]
            groups = []
            for group_key, label, color in categories:
                stats_row = group_stats[group_key][sensor]  # type: ignore[index]
                groups.append((group_key, label, color or machine_color, stats_row))
            present = [g[3] for g in groups if g[3] is not None]
            if present:
                lo = min(float(g["p05"]) for g in present)
                hi = max(float(g["p95"]) for g in present)
                pad = (hi - lo) * 0.10 or (abs(lo) * 0.05 + 0.5)
                x_lo, x_hi = lo - pad, hi + pad
            else:
                x_lo, x_hi = 0.0, 1.0
            x_scale = _linear(x_lo, x_hi, panel_left, panel_left + panel_w)
            x_ticks = _nice_ticks(x_lo, x_hi, 3)
            x_ticks, x_decimals = _tick_format(x_ticks, 3)
            if row_index == 0:
                svg.text(panel_left + panel_w / 2, top - 14, sensor, size=11, weight="bold", anchor="middle")
            for tick in x_ticks:
                x = x_scale(tick)
                svg.line(x, row_top, x, row_top + panel_h, stroke=GRID, width=1.0)
                svg.line(x, row_top + panel_h, x, row_top + panel_h + 4, stroke=AXIS, width=1.0)
                svg.text(x, row_top + panel_h + 15, f"{tick:.{x_decimals}f}", size=8, fill=MUTED, anchor="middle")
            svg.line(panel_left, row_top + panel_h, panel_left + panel_w, row_top + panel_h, stroke=AXIS, width=1.0)
            band = panel_h / len(groups)
            for index, (group_key, label, color, stats_row) in enumerate(groups):
                center_y = row_top + (index + 0.5) * band
                if column_index == 0:
                    svg.text(panel_left - 8, center_y + 3.5, label, size=9, fill=INK, anchor="end")
                if stats_row is None or int(stats_row["n"]) == 0:
                    svg.text(panel_left + panel_w / 2, center_y + 3.5, "n = 0", size=8.5, fill=MUTED, anchor="middle")
                    continue
                svg.line(x_scale(float(stats_row["p05"])), center_y, x_scale(float(stats_row["p95"])), center_y,
                         stroke=color, width=1.4, opacity=0.85)
                svg.line(x_scale(float(stats_row["p25"])), center_y, x_scale(float(stats_row["p75"])), center_y,
                         stroke=color, width=6.0, linecap="round")
                svg.circle(x_scale(float(stats_row["median"])), center_y, 3.6, fill="#ffffff",
                           stroke=color, stroke_width=2.0)
            counts = [int(group[3]["n"]) if group[3] is not None else 0 for group in groups]
            svg.text(panel_left + panel_w - 2, row_top + 11,
                     f"n {counts[0]:,} / {counts[1]:,} / {counts[2]:,}", size=8, fill=MUTED, anchor="end")
    _footer(svg, (
        "n values are normal / normal_regime_change / active samples. Axis ranges differ by panel and are clipped to the p05-p95 span across the three groups.",
        "Normal and regime-change rows are inactive (active_event_count = 0). Units and valid ranges are undocumented. Data is simulated (seed 42).",
    ), height - 46)
    return svg.render()


# ---------------------------------------------------------------------------
# Figure 5: event type effects heatmap
# ---------------------------------------------------------------------------

def _heat_color(value: float, scale: float) -> str:
    neutral = (247, 249, 252)
    positive = (220, 38, 38)
    negative = (37, 99, 235)
    t = max(-1.0, min(1.0, value / scale)) if scale else 0.0
    target = positive if t >= 0 else negative
    magnitude = abs(t)
    rgb = tuple(round(neutral[i] + (target[i] - neutral[i]) * magnitude) for i in range(3))
    return "#%02x%02x%02x" % rgb


def render_event_type_effects(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    machine_ids = list(machines)
    width, height = 1400, 500
    title = "Figure 5. Event-type sensor differences vs normal baseline (single-event samples)"
    description = "Heatmaps of standardized mean differences between single-event samples and normal samples for each machine, fault type, and sensor."
    svg = Svg(width, height, title, description)
    _header(svg, title, "Standardized mean difference = (event mean - normal mean) / normal SD, within one machine. Single-event samples only.")
    max_abs = 0.0
    for machine_id in machine_ids:
        effects = machines[machine_id]["single_event_type_effects"]  # type: ignore[index]
        for fault_type in FAULT_TYPES:
            for sensor in SENSOR_COLUMNS:
                entry = effects[fault_type]["sensors"][sensor]  # type: ignore[index]
                if entry is not None and entry.get("standardized_mean_diff") is not None:
                    max_abs = max(max_abs, abs(float(entry["standardized_mean_diff"])))
    scale = max(1.0, math.ceil(max_abs * 10.0) / 10.0)

    label_w, cell_w, cell_h = 176, 66, 46
    block_w = label_w + cell_w * len(SENSOR_COLUMNS)
    gap = 60
    total_w = len(machine_ids) * block_w + (len(machine_ids) - 1) * gap
    start_x = (width - total_w) / 2
    top = 152
    for block_index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        block_x = start_x + block_index * (block_w + gap)
        color = _machine_color(str(info["machine_type"]))
        svg.rect(block_x, 96, 11, 11, fill=color, rx=2)
        svg.text(block_x + 17, 106, _machine_label(machine_id, str(info["machine_type"])), size=12, weight="bold")
        effects = info["single_event_type_effects"]  # type: ignore[index]
        for column_index, sensor in enumerate(SENSOR_COLUMNS):
            svg.text(block_x + label_w + (column_index + 0.5) * cell_w, top - 9, sensor,
                     size=8, fill=MUTED, anchor="middle")
        for row_index, fault_type in enumerate(FAULT_TYPES):
            row_y = top + row_index * cell_h
            count = int(effects[fault_type]["sample_count"])  # type: ignore[index]
            svg.text(block_x + label_w - 9, row_y + cell_h / 2 + 3.5,
                     f"{FAULT_LABELS[fault_type]} (n={count:,})", size=9, anchor="end")
            for column_index, sensor in enumerate(SENSOR_COLUMNS):
                cell_x = block_x + label_w + column_index * cell_w
                entry = effects[fault_type]["sensors"][sensor]  # type: ignore[index]
                value = None if entry is None else entry.get("standardized_mean_diff")
                if value is None:
                    svg.rect(cell_x + 1, row_y + 1, cell_w - 2, cell_h - 2, fill="#f1f5f9", rx=2)
                    svg.text(cell_x + cell_w / 2, row_y + cell_h / 2 + 3.5, "n/a", size=9,
                             fill=MUTED, anchor="middle")
                else:
                    fill = _heat_color(float(value), scale)
                    strong = abs(float(value)) > 0.55 * scale
                    svg.rect(cell_x + 1, row_y + 1, cell_w - 2, cell_h - 2, fill=fill, rx=2)
                    svg.text(cell_x + cell_w / 2, row_y + cell_h / 2 + 3.5, f"{float(value):+.2f}", size=10,
                             fill="#ffffff" if strong else INK, anchor="middle",
                             weight="bold" if strong else "normal")
    legend_y = top + len(FAULT_TYPES) * cell_h + 46
    svg.text(start_x, legend_y - 10,
             f"Colour scale: standardized difference from -{scale:.1f} (blue) to +{scale:.1f} (red)", size=9.5, fill=MUTED)
    swatches = 9
    swatch_w = 54
    for index in range(swatches):
        value = -scale + 2.0 * scale * index / (swatches - 1)
        svg.rect(start_x + index * swatch_w, legend_y, swatch_w - 2, 14,
                 fill=_heat_color(value, scale), rx=1)
    for index, value in ((0, -scale), (4, 0.0), (8, scale)):
        svg.text(start_x + index * swatch_w + (swatch_w - 2) / 2, legend_y + 28, f"{value:+.1f}",
                 size=8.5, fill=MUTED, anchor="middle")
    _footer(svg, (
        "Rows: single-event samples (exactly one active event) grouped by its fault type, compared with normal rows (condition_label = normal) on the same machine.",
        "Overlap samples are excluded because two event types are active together. Association only; units are undocumented. Data is simulated (seed 42).",
    ), height - 44)
    return svg.render()


# ---------------------------------------------------------------------------
# Figure 6: machine comparison
# ---------------------------------------------------------------------------

def render_machine_comparison(summary: dict[str, object]) -> str:
    machines: dict[str, dict[str, object]] = summary["machines"]  # type: ignore[assignment]
    sessions: list[dict[str, object]] = summary["sessions"]  # type: ignore[assignment]
    machine_ids = list(machines)
    width, height = 1400, 620
    title = "Figure 6. Machine comparison: active time, event mix, and session active share"
    description = "Three panels comparing the simulated lathe and simulated router on active row share, event sessions, event types, and active share of eventful sessions."
    svg = Svg(width, height, title, description)
    _header(svg, title, "Rates and counts from the processed dataset. Axis and bar colours identify the machine; panels A and B use the same two machine colours.")
    for index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        color = _machine_color(str(info["machine_type"]))
        x = 28 + index * 330
        svg.rect(x, 66, 12, 12, fill=color, rx=2)
        svg.text(x + 18, 76, _machine_label(machine_id, str(info["machine_type"])), size=10.5)

    margin, gap = 40, 36
    panel_w = (width - 2 * margin - 2 * gap) / 3
    panel_top, panel_bottom = 140, 520
    plot_h = panel_bottom - panel_top
    panel_x = [margin + i * (panel_w + gap) for i in range(3)]
    svg.text(panel_x[0], 112, "A. Active rows and event sessions", size=12, weight="bold")
    svg.text(panel_x[1], 112, "B. Distinct events by fault type", size=12, weight="bold")
    svg.text(panel_x[2], 112, "C. Active share in sessions with events", size=12, weight="bold")

    # Panel A: grouped bars, two metrics.
    plot_left = panel_x[0] + 44
    plot_w = panel_w - 56
    svg.text(panel_x[0] + 10, panel_top + plot_h / 2, "Percent", size=10, fill=MUTED,
             anchor="middle", rotate=-90)
    metrics = (
        ("Active rows", "(of all rows)", lambda info: float(info["active_percentage"])),
        ("Sessions with events", "(of all sessions)",
         lambda info: float(info["session_summary"]["sessions_with_events_percentage"])),
    )
    y_scale = _linear(0.0, 100.0, panel_bottom, panel_top)
    _draw_y_axis(svg, (plot_left, panel_top, plot_w, plot_h), [0, 25, 50, 75, 100], y_scale, 0, grid=True, labels=True)
    group_w = plot_w / len(metrics)
    bar_w = 42
    for group_index, (label, sublabel, getter) in enumerate(metrics):
        center = plot_left + (group_index + 0.5) * group_w
        for machine_index, machine_id in enumerate(machine_ids):
            info = machines[machine_id]
            color = _machine_color(str(info["machine_type"]))
            value = getter(info)
            x = center + (machine_index - 0.5) * (bar_w + 10) - bar_w / 2
            svg.rect(x, y_scale(value), bar_w, y_scale(0.0) - y_scale(value), fill=color, opacity=0.9, rx=2)
            svg.text(x + bar_w / 2, y_scale(value) - 5, f"{value:.1f}%", size=9, anchor="middle")
        svg.text(center, panel_bottom + 16, label, size=9, anchor="middle")
        svg.text(center, panel_bottom + 28, sublabel, size=8.5, fill=MUTED, anchor="middle")

    # Panel B: events by fault type.
    plot_left = panel_x[1] + 44
    plot_w = panel_w - 56
    max_events = max(
        int(machines[mid]["events"]["events_by_type"][ft])  # type: ignore[index]
        for mid in machine_ids for ft in FAULT_TYPES
    )
    y_max = max(1, max_events + 1)
    y_scale = _linear(0.0, y_max, panel_bottom, panel_top)
    y_ticks = _nice_ticks(0.0, float(y_max), max_events + 1)
    y_ticks, y_decimals = _tick_format(y_ticks, 4)
    _draw_y_axis(svg, (plot_left, panel_top, plot_w, plot_h), y_ticks, y_scale, y_decimals, grid=True, labels=True)
    svg.text(panel_x[1] + 10, panel_top + plot_h / 2, "Distinct events", size=10, fill=MUTED,
             anchor="middle", rotate=-90)
    group_w = plot_w / len(FAULT_TYPES)
    bar_w = 22
    for group_index, fault_type in enumerate(FAULT_TYPES):
        center = plot_left + (group_index + 0.5) * group_w
        for machine_index, machine_id in enumerate(machine_ids):
            info = machines[machine_id]
            color = _machine_color(str(info["machine_type"]))
            value = int(info["events"]["events_by_type"][fault_type])  # type: ignore[index]
            x = center + (machine_index - 0.5) * (bar_w + 6) - bar_w / 2
            svg.rect(x, y_scale(value), bar_w, y_scale(0.0) - y_scale(value), fill=color, opacity=0.9, rx=2)
            svg.text(x + bar_w / 2, y_scale(value) - 4, str(value), size=9, anchor="middle")
        svg.text(center, panel_bottom + 16, FAULT_LABELS[fault_type], size=8.5, anchor="middle")

    # Panel C: active share of sessions with events.
    label_area = 100
    plot_left = panel_x[2] + label_area
    plot_w = panel_w - label_area - 12
    svg.text(plot_left + plot_w / 2, panel_bottom + 31, "Active share of session (%)", size=10, fill=MUTED,
             anchor="middle")

    def c_scale(value: float) -> float:
        return plot_left + value / 100.0 * plot_w
    for tick in (0, 25, 50, 75, 100):
        x = c_scale(float(tick))
        svg.line(x, panel_top, x, panel_bottom, stroke=GRID, width=1.0)
        svg.line(x, panel_bottom, x, panel_bottom + 4, stroke=AXIS, width=1.0)
        svg.text(x, panel_bottom + 15, str(tick), size=8.5, fill=MUTED, anchor="middle")
    svg.line(plot_left, panel_bottom, plot_left + plot_w, panel_bottom, stroke=AXIS, width=1.0)
    row_band = plot_h / len(machine_ids)
    jitter = (-7.0, -3.5, 0.0, 3.5, 7.0)
    for row_index, machine_id in enumerate(machine_ids):
        info = machines[machine_id]
        color = _machine_color(str(info["machine_type"]))
        center_y = panel_top + (row_index + 0.5) * row_band
        eventful = sorted(
            (s for s in sessions if s["machine_id"] == machine_id and int(s["event_count"]) > 0),
            key=lambda s: float(s["active_percentage"]),
        )
        svg.text(plot_left - 9, center_y + 3.5,
                 f"{_machine_short(str(info['machine_type']))} ({len(eventful)})", size=9.5, anchor="end")
        for index, session in enumerate(eventful):
            cy = center_y + jitter[index % len(jitter)]
            svg.circle(c_scale(float(session["active_percentage"])), cy, 4.6, fill=color,
                       stroke="#ffffff", stroke_width=0.8, opacity=0.8)
        eventful_stats = info["session_summary"]["eventful_session_active_percentage"]  # type: ignore[index]
        if eventful_stats:
            med = float(eventful_stats["median"])
            svg.line(c_scale(med), center_y - 22, c_scale(med), center_y + 22, stroke=INK, width=2.0)
            svg.text(c_scale(med) + 5, center_y - 24, f"median {med:.1f}%", size=8.5, fill=INK)
    _footer(svg, (
        "Panel C shows the 25 sessions with events (14 lathe, 11 router); the 57 sessions without events have 0% active samples and are not plotted. Each dot is one session.",
        "All values describe this simulated dataset only (seed 42). Raw sensor scales and units are not documented; see Figure 1 and the report for value ranges.",
    ), height - 44)
    return svg.render()


FIGURES: tuple[tuple[str, object], ...] = (
    ("fig1_sensor_distributions.svg", render_sensor_distributions),
    ("fig2_session_overview.svg", render_session_overview),
    ("fig3_event_timeline.svg", render_event_timeline),
    ("fig4_state_profiles.svg", render_state_profiles),
    ("fig5_event_type_effects.svg", render_event_type_effects),
    ("fig6_machine_comparison.svg", render_machine_comparison),
)


def write_figures(summary: dict[str, object], figures_dir: str | Path) -> list[Path]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, renderer in FIGURES:
        path = figures_dir / filename
        path.write_text(renderer(summary), encoding="utf-8", newline="\n")  # type: ignore[operator]
        written.append(path)
    return written
