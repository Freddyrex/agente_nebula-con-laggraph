"""Genera las figuras del informe (PDF, escala de grises) a partir de eval/results/*.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
FIG_DIR = ROOT / "report" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dddddd",
        "grid.linewidth": 0.5,
        "hatch.linewidth": 0.6,
    }
)

GRAY_FILL = ["#4d4d4d", "#bdbdbd"]
HATCH = ["", "//"]


CONFIG_LABELS = {"determinista": "Deterministic", "equilibrada": "Balanced", "creativa": "Creative"}
PROMPT_LABELS = {"zeroshot": "Zero-shot", "fewshot": "Few-shot", "cot": "Chain-of-thought"}
SYSTEM_LABELS = {"cadena_simple": "Simple chain", "grafo_completo": "Full graph"}


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bars(ax, labels, series, ylabel, ylim=(0, 1)):
    n = len(series)
    width = 0.8 / n
    xs = range(len(labels))
    for i, (name, values) in enumerate(series):
        offs = [x - 0.4 + width * (i + 0.5) for x in xs]
        bars = ax.bar(offs, values, width=width * 0.95, color=GRAY_FILL[i], edgecolor="black",
                      linewidth=0.4, hatch=HATCH[i], label=name)
        for b, v in zip(bars, values):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                        fontsize=6.5, xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=n)


def fig_e1() -> None:
    rows = _read("e1.csv")
    labels = [f"{CONFIG_LABELS[r['config']]}\n(T={float(r['temperature']):.1f})" for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    _bars(
        ax,
        labels,
        [
            ("Accuracy", [float(r["exactitud"]) for r in rows]),
            ("Consistency", [float(r["consistencia"]) for r in rows]),
        ],
        "Score (0--1)",
    )
    ax.set_title("E1: Draft sampling")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e1.pdf")
    plt.close(fig)


def fig_e2() -> None:
    rows = _read("e2.csv")
    labels = [PROMPT_LABELS[r["prompt"]] for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    _bars(ax, labels, [("Routing accuracy", [float(r["accuracy"]) for r in rows])], "Accuracy (0--1)")
    ax.set_title("E2: Routing prompt strategies")
    ax.legend_.remove()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e2.pdf")
    plt.close(fig)

    # Latencia en figura separada (un solo eje por gráfica).
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    lat = [float(r["latencia_ms_media"]) / 1000 for r in rows]
    _bars(ax, labels, [("Mean latency (s)", lat)], "Mean latency (s)", ylim=(0, max(lat) * 1.25))
    ax.set_title("E2: Mean latency by strategy")
    ax.legend_.remove()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e2_latencia.pdf")
    plt.close(fig)


def fig_e3() -> None:
    rows = _read("e3.csv")
    labels = [SYSTEM_LABELS[r["sistema"]] for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    _bars(ax, labels, [("Success rate", [float(r["tasa_exito"]) for r in rows])], "Success rate (0--1)")
    ax.set_title("E3: Success by agent design")
    ax.legend_.remove()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e3.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    calls = [float(r["llm_calls_media"]) for r in rows]
    _bars(ax, labels, [("LLM calls per case", calls)], "Mean LLM calls", ylim=(0, max(calls) * 1.3))
    ax.set_title("E3: LLM calls per case")
    ax.legend_.remove()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_e3_llamadas.pdf")
    plt.close(fig)


def _tabular(headers: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    cols = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(lines)


def write_tables() -> None:
    """Escribe report/experiments_tables.tex a partir de los CSV de eval/results."""
    parts = []
    e1 = _read("e1.csv")
    parts.append(_tabular(
        ["Configuration", "Temp.", "Top-p", "Top-k", "Accuracy", "Consistency"],
        [[CONFIG_LABELS[r["config"]], r["temperature"], r["top_p"], r["top_k"], f"{float(r['exactitud']):.3f}",
          f"{float(r['consistencia']):.3f}"] for r in e1],
        "E1: Accuracy and consistency by sampling configuration (16 cases $\\times$ 3 repetitions).",
        "tab:e1",
    ))
    e2 = _read("e2.csv")
    parts.append(_tabular(
        ["Strategy", "Routing accuracy", "Mean latency (ms)"],
        [[PROMPT_LABELS[r["prompt"]], f"{float(r['accuracy']):.3f}", f"{float(r['latencia_ms_media']):.0f}"] for r in e2],
        "E2: Routing accuracy and mean latency by prompt strategy.",
        "tab:e2",
    ))
    e3 = _read("e3.csv")
    parts.append(_tabular(
        ["System", "Success rate", "Mean LLM calls", "Mean latency (ms)"],
        [[SYSTEM_LABELS[r["sistema"]], f"{float(r['tasa_exito']):.3f}", f"{float(r['llm_calls_media']):.2f}",
          f"{float(r['latencia_ms_media']):.0f}"] for r in e3],
        "E3: Success rate, LLM calls, and latency for both agent designs.",
        "tab:e3",
    ))
    (ROOT / "report" / "experiments_tables.tex").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_e1()
    fig_e2()
    fig_e3()
    write_tables()
    print(f"OK {FIG_DIR}")


if __name__ == "__main__":
    main()
