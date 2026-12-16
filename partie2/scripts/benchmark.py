"""Évalue le contrôleur classique sur une grille de conditions et produit tableaux + graphiques.

    python scripts/benchmark.py                 # grille complète (~5 min)
    python scripts/benchmark.py --quick         # version courte (~1 min)

Sorties dans results/ : benchmark_raw.csv (un déchet par ligne), benchmark_summary.csv, *.png
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from wastesim.sim import Episode, EpisodeConfig

OUT = ROOT / "results"
OUTCOMES = ["correct_bin", "wrong_bin", "missed", "dropped", "unresolved"]


def run(grid, seeds):
    rows = []
    for g in grid:
        for seed in seeds:
            cfg = EpisodeConfig(seed=seed, **{k: v for k, v in g.items() if k != "experiment"})
            for r in Episode(cfg).run():
                r.update(g)
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = range(4 if args.quick else 10)
    base = dict(n_objects=6, spawn_interval=4.0)
    grid = []
    for v in [0.15, 0.25, 0.35, 0.5]:
        grid.append(dict(experiment="vitesse_tapis", belt_speed=v, **base))
    for n in [0.0, 0.005, 0.01, 0.02]:
        grid.append(dict(experiment="bruit_position", belt_speed=0.25, pos_noise=n, **base))
    for lat in [0.0, 0.05, 0.1, 0.2]:
        grid.append(dict(experiment="latence", belt_speed=0.5, latency=lat, latency_known=False, **base))
    for gap in [2.5, 3.0, 4.0, 5.0]:
        grid.append(dict(experiment="cadence", belt_speed=0.25, **{**base, "spawn_interval": gap}))
    for e in [0.0, 0.1, 0.2, 0.3]:
        grid.append(dict(experiment="erreur_classif", belt_speed=0.25, class_error=e, **base))

    t0 = time.time()
    df = run(grid, seeds)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "benchmark_raw.csv", index=False)
    knob = {"vitesse_tapis": "belt_speed", "bruit_position": "pos_noise", "latence": "latency",
            "cadence": "spawn_interval", "erreur_classif": "class_error"}
    summ = []
    for exp, col in knob.items():
        sub = df[df.experiment == exp]
        s = sub.groupby(col).agg(n=("outcome", "size"),
                                 taux_tri_correct=("outcome", lambda o: (o == "correct_bin").mean()),
                                 taux_saisie=("outcome", lambda o: o.isin(["correct_bin", "wrong_bin"]).mean()),
                                 cycle_moyen_s=("cycle_time", "mean")).reset_index().rename(columns={col: "valeur"})
        s.insert(0, "experience", exp)
        summ.append(s)
    summ = pd.concat(summ)
    summ.to_csv(OUT / "benchmark_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    labels = {"vitesse_tapis": "vitesse du tapis (m/s)", "bruit_position": "bruit de position (m)",
              "latence": "latence non compensée (s), tapis 0,5 m/s", "cadence": "intervalle entre déchets (s)",
              "erreur_classif": "taux d'erreur de classification"}
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    for ax, (exp, col) in zip(axes, knob.items()):
        s = summ[summ.experience == exp]
        ax.plot(s.valeur, s.taux_tri_correct * 100, "o-", color="#1f6f8b", label="trié dans le bon bac")
        ax.plot(s.valeur, s.taux_saisie * 100, "s--", color="#99a8b2", label="saisi")
        ax.set_xlabel(labels[exp])
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% des déchets")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Contrôleur classique : robustesse aux conditions de la ligne")
    fig.tight_layout()
    fig.savefig(OUT / "benchmark.png", dpi=120)

    cls = df[df.experiment == "vitesse_tapis"].groupby(["cls", "outcome"]).size().unstack(fill_value=0)
    cls = cls.div(cls.sum(axis=1), axis=0)[[c for c in OUTCOMES if c in cls.columns]] * 100
    ax = cls.plot.barh(stacked=True, figsize=(8, 3.6), color=["#2e8b57", "#e0a800", "#c0392b", "#7f8c8d", "#bbb"][:len(cls.columns)])
    ax.set_xlabel("% des déchets (toutes vitesses)")
    ax.set_ylabel("")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "benchmark_par_classe.png", dpi=120)
    print(f"\n{len(df)} déchets simulés en {time.time() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
