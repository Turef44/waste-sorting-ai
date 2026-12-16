"""Lien entre les deux parties : la qualité du tri de bout en bout pour chaque stratégie de capteur.

Le simulateur de la partie 2 reçoit, pour chaque déchet, la classe prédite par une stratégie de la
partie 1 (RGB seul, agent RL, SWIR toujours), et l'on mesure la part de déchets déposés dans le
bon bac. Deux modes :

- par défaut, chaque stratégie se trompe avec la probabilité 1 − précision mesurée sur le test de
  la partie 1 (partie1/results/resultats_couts.csv), et la mauvaise classe est tirée au hasard parmi
  les cinq autres ;
- avec --confusion, la classe prédite est tirée des matrices de confusion exportées par la partie 1
  (partie1/results/confusion_<strategie>_cost<c>.csv) : c'est la mesure à faire avec les vraies
  données.

Les déchets suivent la répartition des classes du test de la partie 1 (580 objets), et les mêmes
graines servent à toutes les stratégies : seuls les labels changent d'une stratégie à l'autre.

    python lien/bout_en_bout.py                # ≈ 4 min avec 4 cœurs
    python lien/bout_en_bout.py --episodes 20  # plus rapide, moins précis
"""
import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "partie2" / "src"))

from wastesim.catalog import CLASSES  # noqa: E402
from wastesim.perception import ConfusionClassifier  # noqa: E402
from wastesim.sim import Episode, EpisodeConfig  # noqa: E402

# Conditions de référence du benchmark de la partie 2
REFERENCE = dict(n_objects=6, belt_speed=0.25, spawn_interval=4.0)


class TauxErreur:
    """Se trompe avec la probabilité `erreur` ; la mauvaise classe est tirée parmi les cinq autres.

    Le tirage dépend seulement de (graine, déchet) : d'une stratégie à l'autre, un même déchet
    reçoit le même nombre aléatoire, et un déchet mal classé à faible erreur l'est aussi à forte erreur.
    """

    def __init__(self, erreur, graine):
        self.erreur = erreur
        self.graine = graine

    def __call__(self, nom, vraie):
        rng = np.random.default_rng([self.graine, int(nom.removeprefix("waste"))])
        u, k = rng.random(), int(rng.integers(len(CLASSES) - 1))
        if u < self.erreur:
            return [c for c in CLASSES if c != vraie][k]
        return vraie


def repartition_test():
    """Classes des 580 objets de test de la partie 1, pour tirer les déchets dans les mêmes proportions."""
    lignes = csv.DictReader(open(RACINE / "partie2" / "data" / "waste_catalog.csv"))
    return [ligne["class_name"] for ligne in lignes if ligne["split"] == "test"]


def strategies_depuis_partie1():
    chemin = RACINE / "partie1" / "results" / "resultats_couts.csv"
    strategies = [("parfaite", 0.0, None)]
    for ligne in csv.DictReader(open(chemin)):
        nom = ligne["strategie"] + (f"_cout{ligne['cout_swir']}" if ligne["cout_swir"] else "")
        strategies.append((nom, 1 - float(ligne["precision"]), ligne))
    return strategies


def un_episode(args):
    strategie, erreur, graine, classes, confusion = args
    cfg = EpisodeConfig(seed=graine, classes=classes, **REFERENCE)
    if confusion:
        clf = ConfusionClassifier(confusion, rng=np.random.default_rng(10_000 + graine))
    else:
        clf = TauxErreur(erreur, graine)
    lignes = Episode(cfg, classifier=clf).run()
    for ligne in lignes:
        ligne["strategie"] = strategie
    return lignes


def intervalle_wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - demi, centre + demi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=100, help="épisodes de 6 déchets par stratégie (défaut 100)")
    ap.add_argument("--confusion", action="store_true",
                    help="utiliser les matrices de confusion exportées par la partie 1")
    ap.add_argument("--cost", default="0.1", help="coût de l'agent dont on lit les matrices (défaut 0.1)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=RACINE / "lien" / "results")
    args = ap.parse_args(argv)

    classes = repartition_test()
    if args.confusion:
        dossier = RACINE / "partie1" / "results"
        strategies = [("parfaite", 0.0, None)] + [
            (nom, None, dossier / f"confusion_{fichier}_cost{args.cost}.csv")
            for nom, fichier in (("toujours_rgb", "rgb"), ("agent_rl", "rl"),
                                 ("seuil_entropie", "seuil"), ("toujours_spectre", "spectre"))]
        manquants = [str(c) for _, _, c in strategies[1:] if not c.exists()]
        if manquants:
            sys.exit("matrices absentes, lancer d'abord partie1/active_sensing_rl.py : " + ", ".join(manquants))
        taches = [(nom, 0.0, g, classes, str(c) if c else None)
                  for nom, _, c in strategies for g in range(args.episodes)]
    else:
        strategies = strategies_depuis_partie1()
        taches = [(nom, err, g, classes, None) for nom, err, _ in strategies for g in range(args.episodes)]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        lignes = [ligne for lot in pool.map(un_episode, taches, chunksize=4) for ligne in lot]

    args.out.mkdir(parents=True, exist_ok=True)
    suffixe = "confusion" if args.confusion else "taux_erreur"
    with open(args.out / f"bout_en_bout_{suffixe}_brut.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)

    resume = []
    print(f"\n=== Tri de bout en bout ({args.episodes} épisodes de 6 déchets par stratégie, "
          f"tapis 0,25 m/s, un déchet toutes les 4 s) ===")
    for nom, err, _ in strategies:
        issues = Counter(ligne["outcome"] for ligne in lignes if ligne["strategie"] == nom)
        n = sum(issues.values())
        bon, mauvais = issues["correct_bin"], issues["wrong_bin"]
        bas, haut = intervalle_wilson(bon, n)
        resume.append(dict(strategie=nom, erreur_classe=None if err is None else round(err, 3), n_dechets=n,
                           bon_bac_pct=round(100 * bon / n, 1), ic95_bas=round(100 * bas, 1),
                           ic95_haut=round(100 * haut, 1), mauvais_bac_pct=round(100 * mauvais / n, 1),
                           saisi_pct=round(100 * (bon + mauvais) / n, 1)))
        r = resume[-1]
        err_txt = "" if err is None else f"erreur {100 * err:4.1f} % | "
        print(f"{nom:<24} | {err_txt}bon bac {r['bon_bac_pct']:5.1f} % "
              f"[{r['ic95_bas']:.1f} ; {r['ic95_haut']:.1f}] | mauvais bac {r['mauvais_bac_pct']:4.1f} % "
              f"| saisi {r['saisi_pct']:5.1f} %")
    with open(args.out / f"bout_en_bout_{suffixe}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resume[0].keys()))
        w.writeheader()
        w.writerows(resume)
    print(f"Résultats écrits dans {args.out}")
    return resume


if __name__ == "__main__":
    main()
