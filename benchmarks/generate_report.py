#!/usr/bin/env python3
"""Generate dependency-free SVG charts and a Markdown summary from measured CSV rows."""
import argparse
import csv
import html
import json
import math
from pathlib import Path


COLORS = {
    "naive": "#64748b",
    "coalesced": "#2563eb",
    "shared": "#16a34a",
    "register": "#ea580c",
    "vectorized": "#9333ea",
}

KERNEL_ORDER = {
    "naive": 0,
    "coalesced": 1,
    "shared": 2,
    "register": 3,
    "vectorized": 4,
}


def result_order(row):
    return (
        row["shape_m"], row["shape_n"], row["shape_k"],
        KERNEL_ORDER.get(row["kernel"], 5), row["kernel"],
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit(f"No benchmark data rows in {path}")
    for row in rows:
        if row.get("correct", "").lower() not in {"true", "1"}:
            raise SystemExit(f"Refusing to chart an incorrect result: {row}")
        for key in ("median_us", "gflops", "shape_m", "shape_n", "shape_k"):
            row[key] = float(row[key])
    return rows


def dimensions(row):
    return f"{int(row['shape_m'])}x{int(row['shape_n'])}x{int(row['shape_k'])}"


def write_chart(rows, output_dir, value_key, title, ylabel, filename, normalize=False):
    shapes = sorted(
        {dimensions(row) for row in rows},
        key=lambda item: tuple(int(part) for part in item.split("x")),
    )
    kernels = list(dict.fromkeys(row["kernel"] for row in rows))
    values = {}
    for row in rows:
        value = row[value_key]
        if normalize:
            naive = next(
                (candidate[value_key] for candidate in rows
                 if dimensions(candidate) == dimensions(row)
                 and candidate["kernel"] == "naive"),
                None,
            )
            value = naive / value if naive and value else math.nan
        values[(dimensions(row), row["kernel"])] = value

    width, height = 1000, 520
    left, right, top, bottom = 84, 28, 78, 110
    plot_width, plot_height = width - left - right, height - top - bottom
    available = [value for value in values.values() if math.isfinite(value) and value > 0]
    if not available:
        if normalize:
            (output_dir / filename).write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="120">'
                '<rect width="100%" height="100%" fill="#fff"/>'
                '<text x="360" y="60" text-anchor="middle" '
                'font-family="sans-serif" font-size="16" fill="#334155">'
                'Speedup unavailable: no matching naive measurement in this CSV.'
                '</text></svg>\n',
                encoding="utf-8",
            )
            return
        raise SystemExit(f"No positive values available for {filename}")
    maximum = max(available) * 1.08
    bar_group = plot_width / max(len(shapes), 1)
    bar_width = min(28, bar_group * 0.72 / max(len(kernels), 1))
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="34" text-anchor="middle" '
        f'font-family="sans-serif" font-size="21" font-weight="700">'
        f'{html.escape(title)}</text>',
        f'<text x="18" y="{top + plot_height / 2}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_height / 2})" '
        f'font-family="sans-serif" font-size="13">{html.escape(ylabel)}</text>',
    ]
    for tick in range(6):
        y = top + plot_height * tick / 5
        value = maximum * (1 - tick / 5)
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            'stroke="#e2e8f0"/>'
        )
        elements.append(
            f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{value:.3g}</text>'
        )
    for shape_index, shape in enumerate(shapes):
        center = left + bar_group * (shape_index + 0.5)
        elements.append(
            f'<text x="{center:.1f}" y="{top+plot_height+22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#334155">'
            f'{html.escape(shape)}</text>'
        )
        start = center - len(kernels) * bar_width / 2
        for kernel_index, kernel in enumerate(kernels):
            value = values.get((shape, kernel), math.nan)
            if not math.isfinite(value) or value <= 0:
                continue
            bar_height = value / maximum * plot_height
            x = start + kernel_index * bar_width
            y = top + plot_height - bar_height
            elements.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-2:.1f}" '
                f'height="{bar_height:.1f}" fill="{COLORS.get(kernel, "#334155")}">'
                f'<title>{html.escape(shape)} {html.escape(kernel)}: {value:.5g}</title>'
                '</rect>'
            )
    legend_x = left
    for kernel in kernels:
        elements.append(
            f'<rect x="{legend_x}" y="{height-33}" width="13" height="13" '
            f'fill="{COLORS.get(kernel, "#334155")}"/>'
        )
        elements.append(
            f'<text x="{legend_x+19}" y="{height-22}" font-family="sans-serif" '
            f'font-size="12" fill="#334155">{html.escape(kernel)}</text>'
        )
        legend_x += 120
    elements.append(
        '<text x="500" y="499" text-anchor="middle" font-family="sans-serif" '
        'font-size="10" fill="#64748b">Source: measured rows in the accompanying CSV; '
        'no estimates or interpolated values.</text>'
    )
    elements.append("</svg>")
    (output_dir / filename).write_text("\n".join(elements) + "\n", encoding="utf-8")


def write_summary(rows, output_dir, source):
    gpu_names = sorted({row["gpu"] for row in rows})
    lines = [
        "# Measured Benchmark Summary",
        "",
        f"Source CSV: `{source.name}`. Device(s): {', '.join(gpu_names)}.",
        "All table entries below come from successful, cuBLAS-validated measurements; "
        "charts contain measured rows only.",
        "",
        "| Shape (M x N x K) | Kernel | Median (us) | Mean (us) | Min (us) | "
        "Std dev (us) | TFLOP/s | Speedup vs naive | Max abs error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=result_order):
        speedup = row["speedup_vs_naive"]
        speedup_text = f"{float(speedup):.3f}x" if speedup else "n/a"
        lines.append(
            f"| {dimensions(row)} | {row['kernel']} | {row['median_us']:.3f} | "
            f"{float(row['mean_us']):.3f} | {float(row['min_us']):.3f} | "
            f"{float(row['stddev_us']):.3f} | {row['gflops']/1000:.5f} | "
            f"{speedup_text} | "
            f"{float(row['max_abs_error']):.6g} |"
        )
    lines += [
        "",
        "Latency chart: `performance.svg`. Relative speedup chart: `speedup.svg`.",
        "Speedup uses the measured naive median for the same shape; if a kernel or "
        "naive row is absent, the chart leaves that cell blank.",
        "",
    ]
    (output_dir / "benchmark-summary.md").write_text("\n".join(lines), encoding="utf-8")


def update_readme(rows, readme):
    content = readme.read_text(encoding="utf-8")
    start_marker = "<!-- BEGIN GENERATED RESULTS -->"
    end_marker = "<!-- END GENERATED RESULTS -->"
    if start_marker not in content or end_marker not in content:
        raise SystemExit(f"Generated-results markers not found in {readme}")
    table = [
        "",
        "| Matrix (M x N x K) | Approach | Median (us) | TFLOP/s | Speedup score | Runs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=result_order):
        speedup = row["speedup_vs_naive"]
        speedup_text = f"{float(speedup):.2f}x" if speedup else "n/a"
        table.append(
            f"| {dimensions(row)} | {row['kernel']} | {row['median_us']:.3f} | "
            f"{row['gflops']/1000:.5f} | {speedup_text} | {row['samples']} |"
        )
    before, remainder = content.split(start_marker, 1)
    _, after = remainder.split(end_marker, 1)
    readme.write_text(
        before + start_marker + "\n" + "\n".join(table) + "\n" +
        end_marker + after,
        encoding="utf-8",
    )


def write_dashboard(rows, dashboard_path, source_csv):
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    template_path = Path(__file__).with_name("dashboard_template.html")
    template = template_path.read_text(encoding="utf-8")
    dashboard_rows = []
    numeric_fields = (
        "shape_m", "shape_n", "shape_k", "median_us", "mean_us", "min_us",
        "stddev_us", "gflops", "tflops", "speedup_vs_naive",
        "max_abs_error", "rms_error", "max_rel_error",
    )
    for row in rows:
        item = dict(row)
        for field in numeric_fields:
            try:
                item[field] = float(row[field]) if row[field] else None
            except (KeyError, ValueError):
                item[field] = None
        dashboard_rows.append(item)
    payload = json.dumps(dashboard_rows, separators=(",", ":")).replace("</", "<\\/")
    template = template.replace("__DATA_JSON__", payload)
    template = template.replace("__CSV_NAME__", html.escape(source_csv.name, quote=True))
    dashboard_path.write_text(template, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="benchmark result CSV")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("docs/results"),
        help="directory for generated charts and summary",
    )
    parser.add_argument("--readme", type=Path, help="update measured table in this README")
    parser.add_argument("--html", type=Path, help="write an offline interactive score dashboard")
    args = parser.parse_args()
    rows = read_rows(args.csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_chart(rows, args.output_dir, "median_us", "Measured GEMM Latency",
                "Median kernel latency (microseconds)", "performance.svg")
    write_chart(rows, args.output_dir, "gflops", "Measured GEMM Throughput",
                "Effective throughput (GFLOP/s)", "throughput.svg")
    write_chart(rows, args.output_dir, "median_us", "Measured Speedup vs Naive",
                "Speedup (x)", "speedup.svg", normalize=True)
    write_summary(rows, args.output_dir, args.csv)
    if args.readme:
        update_readme(rows, args.readme)
    if args.html:
        write_dashboard(rows, args.html, args.csv)


if __name__ == "__main__":
    main()
