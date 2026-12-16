"""Tests de la partie 1 sur des données synthétiques (objects.csv n'est pas versionné).

    python -m pytest partie1/tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import active_sensing_rl as asr  # noqa: E402

CLASSES = ["bag", "basket", "cardboard", "filament", "film", "video_tape"]


def faux_objects(chemin, scenes_train=40, scenes_test=12, par_scene=8, graine=0):
    """Un objects.csv au bon format : le RGB sépare mal les classes, le spectre mieux."""
    rng = np.random.default_rng(graine)
    lignes = []
    for split, n_scenes, decalage in (("train", scenes_train, 0), ("test", scenes_test, 1000)):
        for s in range(n_scenes):
            for _ in range(par_scene):
                k = int(rng.integers(len(CLASSES)))
                ligne = {"class_name": CLASSES[k], "split": split, "scene": f"scene{decalage + s}"}
                for c in asr.RGB_COLS:
                    ligne[c] = rng.normal(0.3 * k, 1.0)
                ligne["area_px"] = float(rng.integers(50, 5000))
                for c in asr.SPEC_COLS:
                    ligne[c] = rng.normal(1.0 * k, 1.0)
                lignes.append(ligne)
    pd.DataFrame(lignes).to_csv(chemin, index=False)


def test_recompense_de_l_environnement():
    X = np.zeros((1, 4), dtype=np.float32)
    env = asr.ActiveSensingEnv(X, pred_rgb=np.array([0]), pred_spec=np.array([1]),
                               y_true=np.array([1]), swir_cost=0.1)
    env.reset(seed=0)
    _, r, termine, tronque, _ = env.step(0)  # RGB faux
    assert r == -1.0 and termine and not tronque
    env.reset(seed=0)
    _, r, *_ = env.step(1)  # spectre juste, moins le coût
    assert r == pytest.approx(0.9)


def test_seuil_entropie_trouve_la_frontiere():
    # Le RGB se trompe exactement quand l'entropie dépasse 0,7 ; le spectre a toujours raison.
    ent = np.linspace(0, 1, 100)
    y = np.zeros(100, dtype=int)
    pred_rgb = np.where(ent > 0.7, 1, 0)
    pred_spec = np.zeros(100, dtype=int)
    tau, _ = asr.seuil_entropie(ent, pred_rgb, pred_spec, y, cost=0.1)
    assert 0.69 <= tau < 0.71


def test_chaine_complete(tmp_path):
    donnees = tmp_path / "objects.csv"
    faux_objects(donnees)
    sorties = tmp_path / "results"
    res = asr.main(["--data", str(donnees), "--cost", "0.1", "--timesteps", "2048",
                    "--seeds", "1", "2", "--n-estimators", "20", "--out", str(sorties)])

    assert res["n_test"] == 12 * 8
    s = res["strategies"]
    for nom in ("toujours_rgb", "agent_rl", "toujours_spectre", "seuil_entropie", "oracle"):
        assert 0.0 <= s[nom]["acc"] <= 1.0
    assert s["toujours_rgb"]["swir_pct"] == 0.0
    assert s["toujours_spectre"]["swir_pct"] == 100.0
    assert s["oracle"]["acc"] >= max(s["toujours_rgb"]["acc"], s["toujours_spectre"]["acc"])
    assert len(res["agent_rl_graines"]["par_graine"]) == 2

    cm = pd.read_csv(sorties / "confusion_rl_cost0.1.csv", index_col=0)
    assert list(cm.columns) == asr.ORDRE_PARTIE2      # noms et ordre de la partie 2
    assert cm.index.name == "vraie\\predite"
    sommes = cm.sum(axis=1)
    assert np.allclose(sommes[sommes > 0], 100, atol=0.5)  # % par vraie classe
    assert (sorties / "metrics_cost0.1.json").exists()
