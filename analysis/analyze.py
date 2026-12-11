#!/usr/bin/env python3
"""
Summarizes results/raw.csv from ./kmeans into report-ready tables and figures.

Uses only the standard library. Figures are written as pgfplots .tex files
(\\input them; needs \\usepackage{pgfplots}, \\usepgfplotslibrary{groupplots} and
\\usetikzlibrary{calc}), and also rendered to standalone PDFs if pdflatex is
installed. Tables need \\usepackage{booktabs}.

Usage: python3 analysis/analyze.py [results/raw.csv] [results]
"""

import csv
import os
import re
import statistics
import sys
from collections import defaultdict

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"

# Method order, display names and colors, used everywhere for consistency
METHODS = ["forgy", "random_partition", "farthest_first", "d_squared", "greedy_d_squared", "global"]
LABEL = {
    "forgy": "Forgy",
    "random_partition": "Random partition",
    "farthest_first": "Farthest-first",
    "d_squared": "$k$-means++",
    "greedy_d_squared": "Greedy $k$-means++",
    "global": "Global $k$-means",
}
COLOR = {
    "forgy": "{rgb,255:red,31;green,119;blue,180}",
    "random_partition": "{rgb,255:red,255;green,127;blue,14}",
    "farthest_first": "{rgb,255:red,44;green,160;blue,44}",
    "d_squared": "{rgb,255:red,214;green,39;blue,40}",
    "greedy_d_squared": "{rgb,255:red,148;green,103;blue,189}",
    "global": "{rgb,255:red,90;green,90;blue,90}",
}
MARK = {
    "forgy": "*", "random_partition": "square*", "farthest_first": "triangle*",
    "d_squared": "diamond*", "greedy_d_squared": "pentagon*", "global": "o",
}
DATASET_LABEL = {
    "franti_s1": "S1", "franti_s2": "S2", "franti_s3": "S3", "franti_s4": "S4",
    "pen_digits": "Pen digits",
}
BLOB_RE = re.compile(r"blobs_gap(\d+)_k(\d+)")
WITHIN = 1.01  # "near-optimal" threshold on SSE / reference


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({
                "dataset": r["dataset"], "k": int(r["k"]), "method": r["method"],
                "rep": int(r["rep"]), "sse": float(r["sse"]),
                "iters": int(r["iters"]), "ms": float(r["ms"]),
            })
    return rows


def summarize(rows):
    """Per-run stats for a list of rows from one method (rel must be set)."""
    rel = [r["rel"] for r in rows]
    it = [r["iters"] for r in rows]
    ms = [r["ms"] for r in rows]
    return {
        "n": len(rows),
        "mean_rel": statistics.fmean(rel),
        "median_rel": statistics.median(rel),
        "worst_rel": max(rel),
        "within": sum(x <= WITHIN for x in rel) / len(rel),
        "mean_iters": statistics.fmean(it),
        "median_iters": statistics.median(it),
        "mean_ms": statistics.fmean(ms),
    }


def methods_in(groups):
    return [m for m in METHODS if m in groups]


def fmt_rel(x):
    return f"{x:.3f}" if x < 10 else f"{x:.1f}"


def fmt_ms(x):
    return f"{x:.2f}" if x < 10 else f"{x:.0f}" if x < 1e5 else f"{x / 1000:.0f}\\,s"


def latex_table(stats, path, caption_note=""):
    """booktabs tabular with one row per method."""
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Method & Mean rel.\\ SSE & Median & Worst & Within 1\\% & Mean iters & Mean ms \\\\",
        "\\midrule",
    ]
    for m in methods_in(stats):
        s = stats[m]
        within = f"{100 * s['within']:.0f}\\%"
        lines.append(
            f"{LABEL[m]} & {fmt_rel(s['mean_rel'])} & {fmt_rel(s['median_rel'])} & {fmt_rel(s['worst_rel'])} & "
            f"{within} & {s['mean_iters']:.1f} & {fmt_ms(s['mean_ms'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def pgf_groupplot(series, ks, ylabel, path, ymode="normal"):
    """
    One panel per k, x = gap, one line per method.
    series[k][method] = list of (gap, y).
    """
    # Shared y-range so panels are comparable and can share tick labels
    ys = [y for k in ks for m in series[k] for _, y in series[k][m]]
    lo, hi = min(ys), max(ys)
    if ymode == "log":
        ylim = f"ymin={lo / 1.05:.6g}, ymax={hi * 1.1:.6g}, log ticks with fixed point,"
    else:
        pad = 0.05 * (hi - lo or 1)
        ylim = f"ymin={lo - pad:.6g}, ymax={hi + pad:.6g},"
    lines = [
        "% Requires \\usepackage{pgfplots}, \\usepgfplotslibrary{groupplots} and \\usetikzlibrary{calc}",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        f"    group style={{group size={len(ks)} by 1, horizontal sep=0.9cm, y descriptions at=edge left}},",
        "    width=4.6cm, height=4.2cm,",
        "    xlabel={gap}, xtick={1,2,3,4,6,8},",
        f"    ymode={ymode}, {ylim}",
        "    tick label style={font=\\scriptsize}, label style={font=\\small},",
        "    title style={font=\\small, yshift=-1ex},",
        "    legend style={font=\\scriptsize, draw=none, legend columns=-1, /tikz/every even column/.append style={column sep=0.4em}},",
        "    every axis plot/.append style={thick, mark size=1.6pt},",
        "]",
    ]
    for idx, k in enumerate(ks):
        opts = [f"title={{$k={k}$}}"]
        if idx == 0:
            opts.append(f"ylabel={{{ylabel}}}")
            opts.append("legend to name=methodlegend")
        lines.append(f"\\nextgroupplot[{', '.join(opts)}]")
        for m in methods_in(series[k]):
            pts = " ".join(f"({g},{y:.6g})" for g, y in sorted(series[k][m]))
            lines.append(f"\\addplot[color={COLOR[m]}, mark={MARK[m]}] coordinates {{{pts}}};")
            if idx == 0:
                lines.append(f"\\addlegendentry{{{LABEL[m]}}}")
    lines += [
        "\\end{groupplot}",
        f"\\node[anchor=north] at ($(group c1r1.south west)!0.5!(group c{len(ks)}r1.south east) + (0,-0.9cm)$) {{\\pgfplotslegendfromname{{methodlegend}}}};",
        "\\end{tikzpicture}",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    rows = load(RAW)
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)

    # Reference SSE per dataset = best SSE seen by any run of any method
    ref = {}
    for r in rows:
        ref[r["dataset"]] = min(ref.get(r["dataset"], float("inf")), r["sse"])
    for r in rows:
        r["rel"] = r["sse"] / ref[r["dataset"]]

    by_ds = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_ds[r["dataset"]][r["method"]].append(r)

    out = []  # plain-text summary lines
    out.append(f"Read {len(rows)} runs over {len(by_ds)} datasets from {RAW}.")
    out.append(f"Reference SSE = best SSE of any run on that dataset; rel = SSE / reference; "
               f"'within' = share of runs with rel <= {WITHIN}.")
    out.append("")

    # Real datasets: one table each
    real = [d for d in ["franti_s1", "franti_s2", "franti_s3", "franti_s4", "pen_digits"] if d in by_ds]
    for d in real:
        stats = {m: summarize(rs) for m, rs in by_ds[d].items()}
        latex_table(stats, os.path.join(OUT, "tables", f"{d}.tex"))
        best_by = min((m for m in stats), key=lambda m: rows_best(by_ds[d][m]))
        out.append(f"== {DATASET_LABEL[d]} (k={by_ds[d][next(iter(by_ds[d]))][0]['k']}, "
                   f"reference SSE {ref[d]:.6g}, first reached by {best_by})")
        out.append(f"{'method':<18}{'mean rel':>10}{'median':>9}{'worst':>9}{'within':>8}"
                   f"{'mean it':>9}{'med it':>8}{'mean ms':>10}")
        for m in methods_in(stats):
            s = stats[m]
            out.append(f"{m:<18}{s['mean_rel']:>10.4f}{s['median_rel']:>9.4f}{s['worst_rel']:>9.3f}"
                       f"{100 * s['within']:>7.0f}%{s['mean_iters']:>9.1f}{s['median_iters']:>8.0f}{s['mean_ms']:>10.2f}")
        out.append("")

    # Blobs: aggregate per (gap, k, method)
    blob = defaultdict(lambda: defaultdict(list))  # (gap,k) -> method -> rows
    for d, ms in by_ds.items():
        mt = BLOB_RE.fullmatch(d)
        if not mt:
            continue
        gap, k = int(mt.group(1)), int(mt.group(2))
        for m, rs in ms.items():
            blob[(gap, k)][m] = rs

    if blob:
        gaps = sorted({g for g, _ in blob})
        ks = sorted({k for _, k in blob})
        rel_series = {k: defaultdict(list) for k in ks}
        it_series = {k: defaultdict(list) for k in ks}
        within_series = {k: defaultdict(list) for k in ks}
        for (g, k), ms in blob.items():
            for m, rs in ms.items():
                s = summarize(rs)
                rel_series[k][m].append((g, s["mean_rel"]))
                within_series[k][m].append((g, 100 * s["within"]))
                if m != "global":
                    it_series[k][m].append((g, s["mean_iters"]))

        pgf_groupplot(rel_series, ks, "mean SSE / reference", os.path.join(OUT, "figs", "blobs_rel.tex"), ymode="log")
        pgf_groupplot(within_series, ks, "\\% runs within 1\\%", os.path.join(OUT, "figs", "blobs_within.tex"))
        pgf_groupplot(it_series, ks, "mean iterations", os.path.join(OUT, "figs", "blobs_iters.tex"))

        # Overall blobs table, pooling every run over all gaps and k (global excluded: not run for k=40)
        pooled = defaultdict(list)
        for ms in blob.values():
            for m, rs in ms.items():
                if m != "global":
                    pooled[m] += rs
        latex_table({m: summarize(rs) for m, rs in pooled.items()}, os.path.join(OUT, "tables", "blobs_all.tex"))

        out.append("== Blobs: mean SSE / reference, rows = gap, one block per k")
        for k in ks:
            ms_here = methods_in({m: 1 for g in gaps for m in blob.get((g, k), {})})
            out.append(f"-- k={k}")
            out.append(f"{'gap':<5}" + "".join(f"{m[:14]:>16}" for m in ms_here))
            for g in gaps:
                cells = []
                for m in ms_here:
                    rs = blob.get((g, k), {}).get(m)
                    cells.append(f"{summarize(rs)['mean_rel']:>16.4f}" if rs else f"{'-':>16}")
                out.append(f"{g:<5}" + "".join(cells))
        out.append("")
        out.append("== Blobs: share of runs within 1% of reference")
        for k in ks:
            ms_here = methods_in({m: 1 for g in gaps for m in blob.get((g, k), {})})
            out.append(f"-- k={k}")
            out.append(f"{'gap':<5}" + "".join(f"{m[:14]:>16}" for m in ms_here))
            for g in gaps:
                cells = []
                for m in ms_here:
                    rs = blob.get((g, k), {}).get(m)
                    cells.append(f"{100 * summarize(rs)['within']:>15.0f}%" if rs else f"{'-':>16}")
                out.append(f"{g:<5}" + "".join(cells))
        out.append("")
        out.append("== Blobs: mean Lloyd iterations")
        for k in ks:
            ms_here = [m for m in methods_in({m: 1 for g in gaps for m in blob.get((g, k), {})}) if m != "global"]
            out.append(f"-- k={k}")
            out.append(f"{'gap':<5}" + "".join(f"{m[:14]:>16}" for m in ms_here))
            for g in gaps:
                out.append(f"{g:<5}" + "".join(
                    f"{summarize(blob[(g, k)][m])['mean_iters']:>16.1f}" for m in ms_here))
        out.append("")
        out.append("== Blobs pooled over all gaps and k (global excluded)")
        for m in methods_in(pooled):
            s = summarize(pooled[m])
            out.append(f"{m:<18} mean rel {s['mean_rel']:.4f}  within {100 * s['within']:.0f}%  "
                       f"mean iters {s['mean_iters']:.1f}  mean ms {s['mean_ms']:.2f}")

    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))

    render_pdfs(os.path.join(OUT, "figs"))


def render_pdfs(figdir):
    """Compile each figs/*.tex into a standalone PDF next to it, if pdflatex is available."""
    import shutil
    import subprocess
    import tempfile

    if not shutil.which("pdflatex"):
        print("pdflatex not found; skipping PDF rendering (the .tex figures can still be \\input)")
        return
    for name in sorted(os.listdir(figdir)):
        if not name.endswith(".tex"):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            body = open(os.path.join(figdir, name)).read()
            with open(os.path.join(tmp, "fig.tex"), "w") as f:
                f.write("\\documentclass{standalone}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n"
                        "\\usepgfplotslibrary{groupplots}\n\\usetikzlibrary{calc}\n"
                        "\\begin{document}\n" + body + "\\end{document}\n")
            res = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                                 cwd=tmp, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"failed to render {name}:\n" + res.stdout[-1500:])
                continue
            shutil.copy(os.path.join(tmp, "fig.pdf"), os.path.join(figdir, name[:-4] + ".pdf"))
            print(f"rendered {name[:-4]}.pdf")


def rows_best(rs):
    return min(r["sse"] for r in rs)


if __name__ == "__main__":
    main()
