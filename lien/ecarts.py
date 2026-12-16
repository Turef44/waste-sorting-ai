"""Écarts appariés entre stratégies, à partir des sorties brutes de bout_en_bout.py.

Toutes les stratégies voient les mêmes déchets (mêmes graines) : on compare donc, déchet par déchet,
s'il finit dans le bon bac. L'intervalle à 95 % est obtenu par bootstrap sur les épisodes, car les
déchets d'un même épisode ne sont pas indépendants.

    python lien/ecarts.py
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

RESULTATS = Path(__file__).resolve().parent / "results"
COMPARAISONS = [
    ("agent_rl_cout0.1", "toujours_rgb"),
    ("toujours_spectre", "agent_rl_cout0.1"),
    ("toujours_spectre", "toujours_rgb"),
    ("parfaite", "toujours_spectre"),
]
BACS = {"film": "plastique", "bag": "plastique", "basket": "plastique", "cardboard": "carton",
        "video_tape": "bourrage", "filament": "bourrage"}


def main(fichier="bout_en_bout_taux_erreur_brut.csv", tirages=4000):
    d = pd.read_csv(RESULTATS / fichier)
    d["ok"] = (d["outcome"] == "correct_bin").astype(int)
    p = d.pivot_table(index=["seed", "obj"], columns="strategie", values="ok")
    graines = p.index.get_level_values(0).values
    uniques = np.unique(graines)
    rng = np.random.default_rng(0)
    tirs = [rng.choice(uniques, len(uniques)) for _ in range(tirages)]
    lignes = []
    for a, b in COMPARAISONS:
        x = (p[a] - p[b]).values
        par = {s: x[graines == s] for s in uniques}
        boots = [np.concatenate([par[s] for s in t]).mean() for t in tirs]
        bas, haut = np.percentile(boots, [2.5, 97.5])
        lignes.append(dict(comparaison=f"{a} - {b}", ecart_points=round(100 * x.mean(), 1),
                           ic95_bas=round(100 * bas, 1), ic95_haut=round(100 * haut, 1), n_dechets=len(x)))
        print(f"{a:>18} - {b:<18} : {100 * x.mean():+5.1f} points  [IC 95 % {100 * bas:+.1f} ; {100 * haut:+.1f}]")
    e = d[(d["strategie"] == "toujours_rgb") & d["cls_pred"].notna() & (d["cls"] != d["cls_pred"])]
    meme_bac = (e["cls"].map(BACS) == e["cls_pred"].map(BACS)).mean()
    print(f"Erreurs de classe du RGB seul envoyées quand même dans le bon bac : {100 * meme_bac:.0f} %")
    with open(RESULTATS / fichier.replace("_brut.csv", "_ecarts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)


if __name__ == "__main__":
    main()
