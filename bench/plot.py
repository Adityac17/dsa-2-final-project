"""
Turn results/*.csv into labelled figures and a markdown results table.
Usage: .venv/bin/python bench/plot.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

STYLE = {
    "baseline": dict(color="#C0392B", marker="o", label="A. Baseline (substring counting)"),
    "sa-naive": dict(color="#E67E22", marker="s", label="B. SA, comparison sort + LCP"),
    "sa": dict(color="#1F6FB2", marker="^", label="C. SA, prefix doubling + LCP"),
}
DS_TITLE = {"natural": "Natural-like text", "random": "Uniform random text",
            "allsame": "Adversarial: 'aaaa...a'", "fibonacci": "Fibonacci word (repetitive)"}

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def ok(rows, **kw):
    return [r for r in rows if r.get("status", "ok") == "ok" and all(r[k] == str(v) for k, v in kw.items())]


def fig_time(rows, datasets, fname, title):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.0), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for algo, st in STYLE.items():
            pts = ok(rows, dataset=ds, algo=algo)
            if pts:
                ax.plot([int(r["n"]) for r in pts], [float(r["total_ms"]) for r in pts], **st)
            tos = [r for r in rows if r["dataset"] == ds and r["algo"] == algo and r["status"].startswith("timeout")]
            for r in tos:  # mark the first size that exceeded the per-run limit
                ax.plot([int(r["n"])], [20000], marker="x", color=st["color"], markersize=9, mew=2, ls="none")
                ax.annotate("timeout\n>20 s", (int(r["n"]), 20000), textcoords="offset points", xytext=(0, -26),
                            color=st["color"], fontsize=7.5, ha="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("text length n (characters)")
        ax.set_ylabel("time to find all repeats (ms, log)")
        ax.set_title(DS_TITLE[ds])
        ax.set_ylim(top=60000)
    axes[0][-1].legend(fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, fname))
    plt.close(fig)


def fig_memory(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, ds in zip(axes, ["natural", "allsame"]):
        for algo, st in STYLE.items():
            pts = [r for r in ok(rows, dataset=ds, algo=algo) if int(r["n"]) >= 10000]
            if pts:
                ax.plot([int(r["n"]) for r in pts], [int(r["peak_rss_delta"]) / 2**20 for r in pts], **st)
        sa = [r for r in ok(rows, dataset=ds, algo="sa") if int(r["n"]) >= 10000]
        ax.plot([int(r["n"]) for r in sa], [int(r["index_bytes"]) / 2**20 for r in sa], "k--", lw=1,
                label="SA index size (text + SA + LCP = 9n bytes)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("text length n (characters)")
        ax.set_ylabel("peak extra memory (MiB, log)")
        ax.set_title(DS_TITLE[ds])
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Fig 3. Peak auxiliary memory (process peak RSS growth)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig3_memory.png"))
    plt.close(fig)


def fig_queries(q):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    n = [int(r["n"]) for r in q]
    axes[0].plot(n, [float(r["naive_query_us"]) for r in q], color="#C0392B", marker="o",
                 label="naive scan, O(n·m)")
    axes[0].plot(n, [float(r["sa_query_us"]) for r in q], color="#1F6FB2", marker="^",
                 label="SA binary search, O(m log n)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("text length n")
    axes[0].set_ylabel("time per count query (µs, log)")
    axes[0].set_title("Query time (m = 10)")
    axes[0].legend(fontsize=8)
    axes[1].plot(n, [float(r["breakeven_queries"]) for r in q], color="#2E7D32", marker="D")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("text length n")
    axes[1].set_ylabel("queries needed to repay index build")
    axes[1].set_title("Break-even: build_time / (naive - SA per query)")
    fig.suptitle("Fig 4. Pattern-count queries on natural-like text", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig4_queries.png"))
    plt.close(fig)


def fig_minlen(m):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for algo, st in STYLE.items():
        pts = ok(m, algo=algo)
        axes[0].plot([int(r["L"]) for r in pts], [float(r["total_ms"]) for r in pts], **st)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("minimum phrase length L")
    axes[0].set_ylabel("time (ms, log)")
    axes[0].set_title("Runtime vs L (n = 100k, natural-like)")
    axes[0].legend(fontsize=8)
    pts = ok(m, algo="sa")
    axes[1].bar([str(r["L"]) for r in pts], [int(r["repeats"]) for r in pts], color="#1F6FB2")
    axes[1].set_xlabel("minimum phrase length L")
    axes[1].set_ylabel("maximal repeats reported")
    axes[1].set_yscale("log")
    axes[1].set_title("Output size vs L")
    fig.suptitle("Fig 5. Effect of the minimum length L", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig5_minlen.png"))
    plt.close(fig)


def table(rows, q, m):
    def fmt_ms(r):
        if r["status"] != "ok":
            return r["status"]
        return f"{float(r['total_ms']):.2f}"

    lines = ["# Results tables (generated by bench/plot.py)", ""]
    with open(os.path.join(RES, "environment.txt")) as f:
        lines += ["## Environment", "", "```", f.read().strip(), "```", ""]
    lines += ["## E1. Time to find all maximal repeats, L = 10 (median ms)", ""]
    sizes = sorted({int(r["n"]) for r in rows})
    for ds in DS_TITLE:
        lines += [f"### {DS_TITLE[ds]}", "",
                  "| n | baseline ms | sa-naive ms | sa (doubling) ms | repeats | peak MiB baseline / naive / doubling | doubling rounds | baseline levels |",
                  "|---|---|---|---|---|---|---|---|"]
        for n in sizes:
            cell = {a: next((r for r in rows if r["dataset"] == ds and r["algo"] == a and int(r["n"]) == n), None)
                    for a in STYLE}
            if not any(cell.values()):
                continue
            rep = next((c["repeats"] for c in cell.values() if c and c["status"] == "ok"), "-")
            mem = " / ".join(f"{int(c['peak_rss_delta']) / 2**20:.1f}" if c and c["status"] == "ok" else "-"
                             for c in cell.values())
            rounds = cell["sa"]["rounds"] if cell["sa"] and cell["sa"]["status"] == "ok" else "-"
            levels = cell["baseline"]["levels"] if cell["baseline"] and cell["baseline"]["status"] == "ok" else "-"
            lines.append(f"| {n:,} | " + " | ".join(fmt_ms(c) if c else "-" for c in cell.values())
                         + f" | {rep} | {mem} | {rounds} | {levels} |")
        lines.append("")
    lines += ["## E2. Minimum length sweep (natural, n = 100,000)", "",
              "| L | baseline ms | sa-naive ms | sa ms | repeats |", "|---|---|---|---|---|"]
    for L in sorted({int(r["L"]) for r in m}):
        c = {a: next((r for r in m if r["algo"] == a and int(r["L"]) == L), None) for a in STYLE}
        rep = next((x["repeats"] for x in c.values() if x and x["status"] == "ok"), "-")
        lines.append(f"| {L} | " + " | ".join(fmt_ms(x) if x else "-" for x in c.values()) + f" | {rep} |")
    lines += ["", "## E3. Count queries (natural, 2000 queries, m = 10)", "",
              "| n | SA build ms | SA µs/query | naive µs/query | speed-up | break-even queries | counts agree |",
              "|---|---|---|---|---|---|---|"]
    for r in q:
        lines.append(f"| {int(r['n']):,} | {float(r['build_ms']):.2f} | {float(r['sa_query_us']):.3f} | "
                     f"{float(r['naive_query_us']):.2f} | {r['speedup']}x | {float(r['breakeven_queries']):.0f} | {r['agree']} |")
    with open(os.path.join(RES, "results_tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    rows, q, m = load("scaling.csv"), load("queries.csv"), load("minlen.csv")
    fig_time(rows, ["natural", "random"], "fig1_time_text.png",
             "Fig 1. Finding all repeated phrases (L = 10): realistic inputs")
    fig_time(rows, ["allsame", "fibonacci"], "fig2_time_adversarial.png",
             "Fig 2. Finding all repeated phrases (L = 10): adversarial / repetitive inputs")
    fig_memory(rows)
    fig_queries(q)
    fig_minlen(m)
    table(rows, q, m)
    print("figures and results_tables.md written to results/")


if __name__ == "__main__":
    main()
