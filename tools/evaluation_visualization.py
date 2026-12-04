import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def resolve_input(directory, *names):
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing input in {directory}: {', '.join(names)}")


def read_console_table(path, heading, end_heading):
    section = path.read_text().split(heading, 1)[1].split(end_heading, 1)[0].strip()
    return pd.read_csv(io.StringIO(section), sep=r"\s+")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grid_file = resolve_input(args.data, "validation_threshold_grid.csv", "validation_threshold_grid_from_logs.csv")
    test_file = resolve_input(args.data, "test_performance_summary.csv", "test_summary_from_logs.csv")
    retro_file = resolve_input(args.data, "retrospective_test_log.txt", "retrospective_test_console_log.txt")
    causal_file = resolve_input(args.data, "causal_training_log.md", "overnight_console_log.md")
    grid = pd.read_csv(grid_file, keep_default_na=False)
    test = pd.read_csv(test_file, keep_default_na=False)
    states = read_console_table(retro_file, "MULTICLASS STATE DISCRIMINATION", "Evaluation self-tests:")
    retro = read_console_table(retro_file, "TEST WINDOW-LEVEL METRICS", "MULTICLASS STATE DISCRIMINATION")
    causal = read_console_table(causal_file, "FINAL WINDOW RESULTS", "FINAL PRIMARY EVENT RESULTS")
    key = {"binary_attention": "binary_attention", "chrononet": "multiscale_cnn",
           "multiclass_attention": "four_state_attention"}
    for tag, df in [("retrospective", retro), ("causal", causal)]:
        summary = test[test.branch == tag].set_index("model")
        for row in df.itertuples(index=False):
            assert np.isclose(summary.loc[key[row.model], "auroc"], row.auroc, atol=1e-7)
            assert np.isclose(summary.loc[key[row.model], "average_precision"], row.auprc, atol=1e-7)

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "pdf.fonttype": 42,
                         "figure.facecolor": "white", "savefig.dpi": 400})
    colors = ["#32648c", "#646464", "#a44d45"]
    markers = ["o", "s", "^"]
    model_names = {"binary_attention": "Binary attention",
                   "multiscale_cnn": "Multiscale CNN",
                   "four_state_attention": "Four-state attention"}
    order = list(model_names)

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(args.out / f"{name}.{extension}", bbox_inches="tight")
        plt.close(fig)

    grid["sensitivity_pct"] = 100 * grid["caught"] / grid["eligible"]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.5), layout="constrained", sharex=True, sharey=True)
    for ax, (branch, title) in zip(axes, [("retrospective", "(A) Retrospective preprocessing"),
                                         ("causal", "(B) Causal preprocessing")]):
        for i, (model, data) in enumerate(grid[grid.preprocessing == branch].groupby("model", sort=False)):
            data = data.sort_values("unmatched_alarms_per_day")
            ax.plot(data.unmatched_alarms_per_day, data.sensitivity_pct, marker=markers[i],
                    ms=3.8, lw=1, color=colors[i], label=model)
        ax.set(title=title, ylabel="Event sensitivity (%)", ylim=(-1, max(grid.sensitivity_pct) * 1.12))
        ax.axvline(3, color=".45", ls="--", lw=.8, label="Primary alarm budget")
        ax.grid(axis="y", alpha=.16)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[-1].set_xlabel("Unmatched alarms per 24 h")
    save(fig, "fig5_tradeoff")

    fig, axes = plt.subplots(2, 1, figsize=(5.2, 5.8), layout="constrained")
    x = np.arange(len(order))
    for ax, field, title in zip(axes, ["auroc", "auprc"], ["(A) AUROC", "(B) Average precision"]):
        for offset, df, label, color, marker in [(-.13, retro, "Retrospective", colors[1], "o"),
                                                 (.13, causal, "Causal", colors[0], "s")]:
            series = df.assign(model=df.model.map(key)).set_index("model").loc[order, field]
            ax.scatter(x + offset, series, s=34, color=color, marker=marker, label=label, zorder=3)
        ref = .5 if field == "auroc" else float(causal.prevalence.iloc[0])
        ax.axhline(ref, ls="--", lw=.9, color=colors[2], label="Chance reference")
        ax.set(xticks=x, xticklabels=[model_names[k] for k in order], title=title, ylabel=field.upper())
        ax.grid(axis="y", alpha=.15)
        ax.set_ylim(0, 1 if field == "auroc" else max(retro.auprc.max(), causal.auprc.max()) * 1.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    save(fig, "fig6_test_metrics")

    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.0), layout="constrained")
    r = test[test.branch == "retrospective"].set_index("model").loc[order]
    observed = 100 * r.caught / r.eligible_events
    chance = 100 * r.random_mean_hits / r.eligible_events
    axes[0].scatter(x - .10, observed, s=38, marker="o", color=colors[2], label="Observed")
    axes[0].scatter(x + .10, chance, s=38, marker="s", color=colors[0], label="Matched random mean")
    axes[0].set(xticks=x, xticklabels=[model_names[k] for k in order],
                title="(A) Retrospective random-alarm comparison",
                ylabel="Event sensitivity (%)", ylim=(-.15, max(chance) * 1.35))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(np.arange(len(states)), states.auroc,
                color=[colors[1] if s != "preictal" else colors[2] for s in states.state], width=.6)
    axes[1].axhline(.5, color=colors[0], ls="--", lw=.9, label="Chance reference")
    axes[1].set(xticks=np.arange(len(states)), xticklabels=states.state.str.capitalize(),
                ylabel="One-vs-rest AUROC", title="(B) Retrospective state discrimination", ylim=(0, 1))
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "fig7_baseline_states")

    provenance = {
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [grid_file, test_file, retro_file, causal_file]},
        "fig5": "Archived validation grid; sensitivity calculated from event counts.",
        "fig6": "Original retrospective and causal test tables, cross-checked against the summary.",
        "fig7": "Archived random-baseline means and retrospective state metrics; simulation draws unavailable.",
        "training": "None; archived results, not new model inference."
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Generated:", *(p.name for p in sorted(args.out.glob("*.png"))), sep="\n")


if __name__ == "__main__":
    main()
