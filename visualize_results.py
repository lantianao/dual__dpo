#!/usr/bin/env python3
"""Generate a static visual report for DUAL_DPO experiment results.

The script intentionally uses only the Python standard library. It reads the
existing JSON/log artifacts and writes:
  - an HTML report with inline SVG charts
  - a CSV summary of numeric Dual DPO runs
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


TASK_ORDER = ["bowl", "drawer", "push", "stove"]
TASK_COLORS = {
    "bowl": "#0f766e",
    "drawer": "#d97706",
    "push": "#2563eb",
    "stove": "#be123c",
}


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def numeric_run_id(run_id: Any) -> int | None:
    if isinstance(run_id, int):
        return run_id
    if isinstance(run_id, str) and run_id.isdigit():
        return int(run_id)
    return None


def ordered_tasks(rows: list[dict[str, Any]]) -> list[str]:
    seen = {task for row in rows for task in row.get("final_results", {})}
    ordered = [task for task in TASK_ORDER if task in seen]
    ordered.extend(sorted(seen - set(ordered)))
    return ordered


def normalize_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in results:
        rid = numeric_run_id(item.get("run_id"))
        if rid is None:
            continue

        final_results = item.get("final_results") or {}
        scores = [float(v) for v in final_results.values() if isinstance(v, (int, float))]
        avg_sr = item.get("avg_sr")
        if avg_sr is None and scores:
            avg_sr = round(mean(scores), 1)

        rows.append(
            {
                "run_id": rid,
                "config": item.get("config") or {},
                "final_results": final_results,
                "avg_sr": avg_sr,
                "exceeded_baseline": item.get("exceeded_baseline") or [],
                "stop_condition_met": bool(item.get("stop_condition_met")),
                "diagnosis": item.get("diagnosis", ""),
            }
        )
    return sorted(rows, key=lambda row: row["run_id"])


def parse_threshold(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value)
    return float(match.group(0)) if match else None


def status_thresholds(status: dict[str, Any]) -> dict[str, float]:
    raw = status.get("stop_condition") or {}
    thresholds = {}
    for task, expr in raw.items():
        value = parse_threshold(expr)
        if value is not None:
            thresholds[task] = value
    return thresholds


def parse_eval_logs(eval_dir: Path) -> list[dict[str, Any]]:
    rows = []
    if not eval_dir.exists():
        return rows

    pattern = re.compile(r"Success rate:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)%")
    for path in sorted(eval_dir.glob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        match = pattern.search(text)
        if not match:
            continue
        successes, rollouts, rate = match.groups()
        rows.append(
            {
                "source": path.name,
                "successes": int(successes),
                "rollouts": int(rollouts),
                "success_rate": float(rate),
            }
        )
    return rows


def parse_eval_json(eval_dir: Path) -> list[dict[str, Any]]:
    rows = []
    if not eval_dir.exists():
        return rows

    for path in sorted(eval_dir.glob("*.json")):
        data = load_json(path, {})
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if not isinstance(value, dict):
                continue
            if "success_rate" not in value:
                continue
            rows.append(
                {
                    "source": path.name,
                    "task": key,
                    "successes": value.get("successes"),
                    "rollouts": value.get("rollouts"),
                    "success_rate": round(float(value["success_rate"]) * 100, 1),
                    "task_desc": value.get("task_desc", ""),
                }
            )
    return rows


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def chart_line(rows: list[dict[str, Any]], tasks: list[str]) -> str:
    if not rows:
        return '<p class="empty">No numeric Dual DPO runs found.</p>'

    width, height = 1000, 420
    left, right, top, bottom = 62, 24, 24, 62
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x_for(index: int) -> float:
        if len(rows) == 1:
            return left + plot_w / 2
        return left + index * plot_w / (len(rows) - 1)

    def y_for(value: float) -> float:
        return top + (100 - value) * plot_h / 100

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Dual DPO success rates by run">'
    ]

    for tick in range(0, 101, 20):
        y = y_for(tick)
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" />')
        parts.append(f'<text class="axis-label" x="{left-12}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" />')
    parts.append(f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" />')

    for index, row in enumerate(rows):
        x = x_for(index)
        parts.append(f'<line class="tick" x1="{x:.1f}" y1="{height-bottom}" x2="{x:.1f}" y2="{height-bottom+6}" />')
        if index == 0 or index == len(rows) - 1 or row["run_id"] % 2 == 0:
            parts.append(
                f'<text class="axis-label" x="{x:.1f}" y="{height-bottom+24}" '
                f'text-anchor="middle">run {row["run_id"]}</text>'
            )

    for task in tasks:
        points = []
        for index, row in enumerate(rows):
            value = row["final_results"].get(task)
            if isinstance(value, (int, float)):
                points.append((x_for(index), y_for(float(value)), value, row["run_id"]))
        if len(points) < 2:
            continue
        color = TASK_COLORS.get(task, "#111827")
        point_attr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in points)
        parts.append(f'<polyline class="series" points="{point_attr}" stroke="{color}" />')
        for x, y, value, run_id in points:
            parts.append(
                f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}">'
                f'<title>run {run_id} {esc(task)}: {value}%</title></circle>'
            )

    legend_x = left
    legend_y = height - 16
    for task in tasks:
        color = TASK_COLORS.get(task, "#111827")
        parts.append(f'<circle cx="{legend_x}" cy="{legend_y}" r="5" fill="{color}" />')
        parts.append(f'<text class="legend" x="{legend_x+12}" y="{legend_y+4}">{esc(task)}</text>')
        legend_x += 110

    parts.append("</svg>")
    return "\n".join(parts)


def chart_bar(rows: list[dict[str, Any]], tasks: list[str], selected_ids: list[int]) -> str:
    selected = [row for row in rows if row["run_id"] in selected_ids]
    if not selected:
        return '<p class="empty">No selected runs available for comparison.</p>'

    width, height = 1000, 420
    left, right, top, bottom = 62, 24, 24, 70
    plot_w = width - left - right
    plot_h = height - top - bottom
    group_w = plot_w / max(len(selected), 1)
    bar_gap = 8
    task_count = max(len(tasks), 1)
    bar_w = max((group_w - 36) / task_count - bar_gap, 8)

    def y_for(value: float) -> float:
        return top + (100 - value) * plot_h / 100

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Selected Dual DPO run comparison">'
    ]

    for tick in range(0, 101, 20):
        y = y_for(tick)
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" />')
        parts.append(f'<text class="axis-label" x="{left-12}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    parts.append(f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" />')

    for group_idx, row in enumerate(selected):
        group_x = left + group_idx * group_w + 18
        for task_idx, task in enumerate(tasks):
            value = row["final_results"].get(task)
            if not isinstance(value, (int, float)):
                continue
            x = group_x + task_idx * (bar_w + bar_gap)
            y = y_for(float(value))
            h = height - bottom - y
            color = TASK_COLORS.get(task, "#111827")
            parts.append(
                f'<rect class="bar" x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
                f'height="{h:.1f}" fill="{color}"><title>run {row["run_id"]} '
                f'{esc(task)}: {value}%</title></rect>'
            )
        label_x = group_x + (task_count * (bar_w + bar_gap)) / 2 - bar_gap / 2
        parts.append(
            f'<text class="axis-label" x="{label_x:.1f}" y="{height-bottom+24}" '
            f'text-anchor="middle">run {row["run_id"]}</text>'
        )

    legend_x = left
    legend_y = height - 16
    for task in tasks:
        color = TASK_COLORS.get(task, "#111827")
        parts.append(f'<rect x="{legend_x-5}" y="{legend_y-5}" width="10" height="10" fill="{color}" />')
        parts.append(f'<text class="legend" x="{legend_x+12}" y="{legend_y+4}">{esc(task)}</text>')
        legend_x += 110

    parts.append("</svg>")
    return "\n".join(parts)


def write_csv(path: Path, rows: list[dict[str, Any]], tasks: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["run_id", *tasks, "avg_sr", "beta", "lam", "lr", "steps", "stop_condition_met", "diagnosis"]
        )
        for row in rows:
            cfg = row.get("config") or {}
            writer.writerow(
                [
                    row["run_id"],
                    *[row["final_results"].get(task, "") for task in tasks],
                    row.get("avg_sr", ""),
                    json.dumps(cfg.get("beta", ""), ensure_ascii=False),
                    json.dumps(cfg.get("lam", ""), ensure_ascii=False),
                    json.dumps(cfg.get("lr", ""), ensure_ascii=False),
                    json.dumps(cfg.get("steps", ""), ensure_ascii=False),
                    row.get("stop_condition_met", False),
                    row.get("diagnosis", ""),
                ]
            )


def format_config(config: dict[str, Any]) -> str:
    keys = ["beta", "lam", "lr", "steps", "order"]
    pieces = []
    for key in keys:
        if key in config:
            pieces.append(f"{key}={config[key]}")
    return "; ".join(pieces)


def result_cells(row: dict[str, Any], tasks: list[str], thresholds: dict[str, float]) -> str:
    cells = []
    for task in tasks:
        value = row["final_results"].get(task)
        if isinstance(value, (int, float)):
            threshold = thresholds.get(task)
            cls = ""
            if threshold is not None:
                cls = " pass" if value > threshold else " miss"
            cells.append(f'<td class="num{cls}">{value:g}%</td>')
        else:
            cells.append('<td class="muted">-</td>')
    return "\n".join(cells)


def build_html(
    rows: list[dict[str, Any]],
    tasks: list[str],
    status: dict[str, Any],
    eval_logs: list[dict[str, Any]],
    eval_json_rows: list[dict[str, Any]],
    csv_path: Path,
) -> str:
    thresholds = status_thresholds(status)
    best = max(rows, key=lambda row: row.get("avg_sr") or -1, default=None)
    latest = rows[-1] if rows else None
    status_run = numeric_run_id(status.get("run_id"))
    selected_ids = []
    for candidate in [rows[0]["run_id"] if rows else None, 9, 14, status_run, best["run_id"] if best else None]:
        if isinstance(candidate, int) and candidate not in selected_ids:
            selected_ids.append(candidate)

    threshold_text = ", ".join(f"{task}{status['stop_condition'][task]}" for task in status.get("stop_condition", {}))
    if not threshold_text:
        threshold_text = "not configured"

    summary_cards = [
        ("Runs", len(rows)),
        ("Best avg", f"run {best['run_id']} / {best['avg_sr']}%" if best else "-"),
        ("Latest", f"run {latest['run_id']}" if latest else "-"),
        ("State", status.get("state", "unknown")),
    ]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    table_headers = "".join(f"<th>{esc(task)}</th>" for task in tasks)
    table_rows = []
    for row in rows:
        table_rows.append(
            "<tr>"
            f"<td>run {row['run_id']}</td>"
            f"{result_cells(row, tasks, thresholds)}"
            f"<td class=\"num\">{esc(row.get('avg_sr', '-'))}%</td>"
            f"<td>{esc(format_config(row.get('config') or {}))}</td>"
            f"<td>{esc(row.get('diagnosis', ''))}</td>"
            "</tr>"
        )

    eval_log_rows = []
    for row in eval_logs:
        eval_log_rows.append(
            "<tr>"
            f"<td>{esc(row['source'])}</td>"
            f"<td class=\"num\">{row['successes']}/{row['rollouts']}</td>"
            f"<td class=\"num\">{row['success_rate']:g}%</td>"
            "</tr>"
        )

    eval_json_html_rows = []
    for row in eval_json_rows:
        eval_json_html_rows.append(
            "<tr>"
            f"<td>{esc(row['source'])}</td>"
            f"<td>{esc(row['task'])}</td>"
            f"<td class=\"num\">{esc(row['successes'])}/{esc(row['rollouts'])}</td>"
            f"<td class=\"num\">{row['success_rate']:g}%</td>"
            f"<td>{esc(row.get('task_desc', ''))}</td>"
            "</tr>"
        )

    cards_html = "\n".join(
        f'<div class="metric"><span>{esc(label)}</span><strong>{esc(value)}</strong></div>'
        for label, value in summary_cards
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DUAL_DPO Experiment Report</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #17202a;
      --muted: #667085;
      --line: #d7dee8;
      --panel: #ffffff;
      --page: #f6f8fb;
      --pass: #e7f7ef;
      --miss: #fdecec;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--page);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.5;
    }}
    main {{
      width: min(1180px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 32px 0 48px;
    }}
    h1, h2 {{
      margin: 0 0 12px;
      line-height: 1.2;
    }}
    h1 {{ font-size: 32px; }}
    h2 {{ font-size: 22px; margin-top: 32px; }}
    p {{ margin: 0 0 14px; color: var(--muted); }}
    a {{ color: #0f766e; }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin: 20px 0 24px;
    }}
    .metric {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .metric strong {{
      display: block;
      font-size: 24px;
      color: var(--ink);
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      overflow-x: auto;
      margin-bottom: 18px;
    }}
    .chart {{
      display: block;
      width: 100%;
      min-width: 760px;
      height: auto;
    }}
    .axis, .tick {{ stroke: #667085; stroke-width: 1; }}
    .grid {{ stroke: #e5e9f0; stroke-width: 1; }}
    .series {{ fill: none; stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }}
    .dot {{ stroke: #ffffff; stroke-width: 1.5; }}
    .bar {{ opacity: 0.92; }}
    .axis-label, .legend {{ fill: #475467; font-size: 13px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 900px;
      background: var(--panel);
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }}
    th {{
      color: #344054;
      background: #eef3f8;
      position: sticky;
      top: 0;
      z-index: 1;
    }}
    .num {{ text-align: right; white-space: nowrap; }}
    .pass {{ background: var(--pass); }}
    .miss {{ background: var(--miss); }}
    .muted, .empty {{ color: var(--muted); }}
    .note {{
      border-left: 4px solid #0f766e;
      background: #ffffff;
      padding: 12px 14px;
      border-radius: 0 8px 8px 0;
    }}
  </style>
</head>
<body>
  <main>
    <h1>DUAL_DPO Experiment Report</h1>
    <p>Generated at {esc(generated_at)}. Stop target: {esc(threshold_text)}.</p>
    <p>CSV summary: <a href="{esc(csv_path.name)}">{esc(csv_path.name)}</a></p>

    <section class="metrics">{cards_html}</section>

    <section>
      <h2>Success Rate Trend</h2>
      <p>Numeric Dual DPO runs from <code>dual_dpo_runs/results.json</code>.</p>
      <div class="panel">
        {chart_line(rows, tasks)}
      </div>
    </section>

    <section>
      <h2>Selected Run Comparison</h2>
      <p>First run, strong intermediate runs, stop run, and best-average run when available.</p>
      <div class="panel">
        {chart_bar(rows, tasks, selected_ids)}
      </div>
    </section>

    <section>
      <h2>Run Table</h2>
      <p>Cells shaded green pass the configured stop threshold; red cells miss it.</p>
      <div class="panel">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              {table_headers}
              <th>Avg</th>
              <th>Config</th>
              <th>Diagnosis</th>
            </tr>
          </thead>
          <tbody>
            {''.join(table_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Eval Log Summary</h2>
      <p>Parsed from <code>eval_results/*.log</code>.</p>
      <div class="panel">
        <table>
          <thead><tr><th>Source</th><th>Successes</th><th>Success rate</th></tr></thead>
          <tbody>{''.join(eval_log_rows) or '<tr><td colspan="3" class="muted">No eval logs parsed.</td></tr>'}</tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Eval JSON Summary</h2>
      <p>Parsed from <code>eval_results/*.json</code>.</p>
      <div class="panel">
        <table>
          <thead><tr><th>Source</th><th>Task</th><th>Successes</th><th>Success rate</th><th>Description</th></tr></thead>
          <tbody>{''.join(eval_json_html_rows) or '<tr><td colspan="5" class="muted">No eval JSON rows parsed.</td></tr>'}</tbody>
        </table>
      </div>
    </section>

    <p class="note">This report is generated from local artifacts only. It does not rerun training or evaluation.</p>
  </main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DUAL_DPO experiment visualizations.")
    parser.add_argument("--results", default="dual_dpo_runs/results.json", help="Path to Dual DPO results.json")
    parser.add_argument("--status", default="dual_dpo_runs/status.json", help="Path to status.json")
    parser.add_argument("--eval-dir", default="eval_results", help="Directory with eval logs/json files")
    parser.add_argument(
        "--output",
        default="outputs/visualizations/experiment_results.html",
        help="HTML report output path",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="CSV output path. Defaults to dual_dpo_runs_summary.csv next to the HTML report.",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    status_path = Path(args.status)
    eval_dir = Path(args.eval_dir)
    output_path = Path(args.output)
    csv_path = Path(args.csv) if args.csv else output_path.with_name("dual_dpo_runs_summary.csv")

    results = load_json(results_path, [])
    if not isinstance(results, list):
        raise ValueError(f"Expected a list in {results_path}")

    rows = normalize_rows(results)
    tasks = ordered_tasks(rows)
    status = load_json(status_path, {})
    eval_logs = parse_eval_logs(eval_dir)
    eval_json_rows = parse_eval_json(eval_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, rows, tasks)
    output_path.write_text(
        build_html(rows, tasks, status, eval_logs, eval_json_rows, csv_path),
        encoding="utf-8",
    )

    print(f"Report written to {output_path}")
    print(f"CSV written to {csv_path}")


if __name__ == "__main__":
    main()
