"""Collect the Problem 3 sweep results into tables and figures.

Usage: python experiments/summarize.py
Reads sweeps/<group>/<job>_s<seed>/{summary,history}.json and writes
experiments/results/{results.csv,results.md,*.png}. Values are the best
validation PPL of each run (the checkpoint train.py keeps), as mean ± sample
standard deviation over seeds.
"""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEPS = ROOT / "sweeps"
OUT = ROOT / "experiments" / "results"


def load():
    runs = defaultdict(list)
    for summary in sorted(SWEEPS.glob("*/*_s*/summary.json")):
        group = summary.parent.parent.name
        name, seed = re.fullmatch(r"(.+)_s(\d+)", summary.parent.name).groups()
        s = json.loads(summary.read_text())
        config = json.loads((summary.parent / "run_config.json").read_text())
        history = json.loads((summary.parent / "history.json").read_text())
        runs[(group, name)].append({"seed": int(seed), "ppl": s["best_val_perplexity"],
                                    "params": s["parameters"], "best_step": s["best_step"],
                                    "seconds": s["train_seconds"], "model": config["model"],
                                    "train": config["train"], "history": history})
    return runs


def row(group, name, rs):
    ppl = [r["ppl"] for r in rs]
    m = rs[0]["model"]
    return {"group": group, "name": name, "n_layer": m["n_layer"], "n_embd": m["n_embd"],
            "n_head": m["n_head"], "norm": m.get("norm", "post"), "params": rs[0]["params"],
            "batch_size": rs[0]["train"]["batch_size"], "steps": rs[0]["train"]["max_steps"],
            "optimizer": rs[0]["train"].get("optimizer", "adamw"),
            "lr": rs[0]["train"]["learning_rate"],
            "muon_lr": float(re.search(r"mlr([\d.e-]+?)(_|$)", name).group(1)) if "mlr" in name else None,
            "seeds": len(rs), "ppl_mean": statistics.mean(ppl),
            "ppl_std": statistics.stdev(ppl) if len(ppl) > 1 else 0.0,
            "ppl_runs": " / ".join(f"{p:.4f}" for p in ppl),
            "best_step_mean": statistics.mean(r["best_step"] for r in rs),
            "train_seconds_mean": statistics.mean(r["seconds"] for r in rs)}


def main():
    runs = load()
    rows = [row(g, n, rs) for (g, n), rs in runs.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = []
    for group in dict.fromkeys(r["group"] for r in rows):
        lines += [f"## {group}", "", "| Run | Norm | Layers | Width | Heads | Optimizer | LR | Batch | Steps | Params | Val PPL (mean ± std) | Best step | Seeds |",
                  "| :-- | :-- | --: | --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: |"]
        for r in sorted((r for r in rows if r["group"] == group), key=lambda r: r["ppl_mean"]):
            lr = f"{r['muon_lr']} / {r['lr']}" if r["optimizer"] == "muon" else f"{r['lr']}"
            lines.append(f"| {r['name']} | {r['norm']} | {r['n_layer']} | {r['n_embd']} | {r['n_head']} | {r['optimizer']} | {lr} | "
                         f"{r['batch_size']} | {r['steps']} | {r['params']:,} | {r['ppl_mean']:.4f} ± {r['ppl_std']:.4f} | "
                         f"{r['best_step_mean']:.0f} | {r['seeds']} |")
        lines.append("")
    (OUT / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))
    plots(runs, rows)


def plots(runs, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping figures")
        return
    by = {(r["group"], r["name"]): r for r in rows}
    base = by.get(("heads", "h8"))

    def errplot(xs, rs, xlabel, fname, logx=False):
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.errorbar(xs, [r["ppl_mean"] for r in rs], yerr=[r["ppl_std"] for r in rs], marker="o", capsize=3)
        if logx:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Validation PPL (mean ± std, 3 seeds)")
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=200)
        plt.close(fig)

    heads = sorted((r for r in rows if r["group"] == "heads"), key=lambda r: r["n_head"])
    if heads:
        errplot([r["n_head"] for r in heads], heads, "Attention heads (width 256, 6 layers)", "heads.png", logx=True)
    depth = sorted([r for r in rows if r["group"] == "depth"] + ([base] if base else []), key=lambda r: r["n_layer"])
    if depth:
        errplot([r["n_layer"] for r in depth], depth, "Layers (width reduced to stay < 5M params)", "depth.png")
    # Post-norm vs pre-norm across depth.
    pre = sorted((r for r in rows if r["group"] == "prenorm"), key=lambda r: r["n_layer"])
    if pre and depth:
        fig, ax = plt.subplots(figsize=(4.8, 3.3))
        pm = sorted((r for r in rows if r["group"] == "prenorm_muon" and r["muon_lr"] == 0.005),
                    key=lambda r: r["n_layer"])
        for rs, label in ((depth, "post-norm, AdamW 3e-4 (baseline)"), (pre, "pre-norm, AdamW 3e-4"),
                          (pm, "pre-norm, Muon 0.005")):
            if not rs:
                continue
            ax.errorbar([r["n_layer"] for r in rs], [r["ppl_mean"] for r in rs],
                        yerr=[r["ppl_std"] for r in rs], marker="o", capsize=3, label=label)
        ax.set_xticks([r["n_layer"] for r in pre])
        ax.set_xlabel("Layers (width reduced to stay < 5M params)")
        ax.set_ylabel("Validation PPL (mean ± std)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "norm_depth.png", dpi=200)
        plt.close(fig)
    # Learning rate: post-norm vs pre-norm (AdamW, baseline size).
    post_lr = [r for r in rows if r["group"] == "adamw"] + ([base] if base else [])
    pre_lr = [r for r in rows if r["group"] == "prenorm_lr"] + [r for r in pre if r["n_layer"] == 6]
    if pre_lr:
        fig, ax = plt.subplots(figsize=(4.8, 3.3))
        for rs, label in ((post_lr, "post-norm"), (pre_lr, "pre-norm")):
            rs = sorted(rs, key=lambda r: r["lr"])
            ax.errorbar([r["lr"] for r in rs], [r["ppl_mean"] for r in rs],
                        yerr=[r["ppl_std"] for r in rs], marker="o", capsize=3, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted({r["lr"] for r in post_lr + pre_lr})
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks], rotation=45, fontsize=7)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("AdamW peak learning rate")
        ax.set_ylabel("Validation PPL (mean ± std)")
        ax.grid(alpha=.3, which="both")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "norm_lr.png", dpi=200)
        plt.close(fig)
    # Batch size at a fixed token budget.
    batch = [r for r in rows if r["group"] == "batch"]
    if batch:
        fig, ax = plt.subplots(figsize=(4.8, 3.3))
        f1 = sorted([r for r in batch if r["lr"] == 3e-4] + ([base] if base else []), key=lambda r: r["batch_size"])
        f3 = sorted([r for r in batch if r["lr"] != 3e-4] + ([base] if base else []), key=lambda r: r["batch_size"])
        for rs, label in ((f1, "lr 3e-4 (fixed)"), (f3, "lr x sqrt(batch/16)")):
            ax.errorbar([r["batch_size"] for r in rs], [r["ppl_mean"] for r in rs],
                        yerr=[r["ppl_std"] for r in rs], marker="o", capsize=3, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128], ["8", "16", "32", "64", "128"])
        ax.set_xlabel("Batch size (tokens seen fixed at 10.24M)")
        ax.set_ylabel("Validation PPL (mean ± std)")
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "batch.png", dpi=200)
        plt.close(fig)
    # Longer training: validation PPL over steps.
    longs = sorted(((k, v) for k, v in runs.items() if k[0].startswith("long")),
                   key=lambda kv: (kv[0][0], kv[1][0]["train"]["max_steps"]))
    if longs:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        series = ([("baseline, 5000 steps", runs[("heads", "h8")])] if base else []) + [(n, v) for (g, n), v in longs]
        for label, rs in series:
            steps = [h["step"] for h in rs[0]["history"]][1:]
            mean = [statistics.mean(r["history"][i]["perplexity"] for r in rs) for i in range(1, len(steps) + 1)]
            ax.plot(steps, mean, label=f"{label} (best {statistics.mean(r['ppl'] for r in rs):.3f})")
        ax.set_yscale("log")
        ax.set_ylim(top=20)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Validation PPL (mean of 3 seeds)")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "long_training.png", dpi=200)
        plt.close(fig)
    curves = {k: v for k, v in runs.items() if k[0] in ("adamw", "muon", "prenorm_lr", "prenorm_muon")}
    if base:
        curves[("heads", "h8")] = runs[("heads", "h8")]
    if curves:
        best = {}
        for (g, n), rs in curves.items():
            label = "baseline AdamW (lr 3e-4)" if n == "h8" else n
            key = "adamw" if g in ("adamw", "heads") else g
            if key not in best or by[(g, n)]["ppl_mean"] < by[best[key][0]]["ppl_mean"]:
                best[key] = ((g, n), label)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        shown = [((("heads", "h8")), "baseline AdamW (lr 3e-4)")] if base else []
        shown += [v for k, v in best.items() if v[0] != ("heads", "h8")]
        for (g, n), label in shown:
            rs = runs[(g, n)]
            steps = [h["step"] for h in rs[0]["history"]][1:]
            mean = [statistics.mean(r["history"][i]["perplexity"] for r in rs) for i in range(1, len(steps) + 1)]
            ax.plot(steps, mean, label=f"{label} ({by[(g, n)]['ppl_mean']:.3f})")
        ax.set_yscale("log")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Validation PPL (mean of 3 seeds)")
        ax.set_ylim(top=30)
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "optimizer_curves.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
