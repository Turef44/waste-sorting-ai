"""Partie 1 : active sensing par apprentissage par renforcement.

Un agent PPO décide, objet par objet, s'il garde la classe prédite par la
caméra RGB (gratuite) ou s'il active la caméra hyperspectrale SWIR, qui coûte
`--cost` dans la récompense.

Exemple (depuis la racine du dépôt) :

    python partie1/active_sensing_rl.py --cost 0.1

La logique est celle du script d'origine (RL.py) : mêmes classifieurs, mêmes
prédictions hors échantillon, même environnement, même PPO, mêmes graines.
Ce qui a été ajouté, sans changer les résultats affichés pour l'agent :
- les réglages en ligne de commande (données, coût, nombre de pas, graines) ;
- une référence sans RL : un seuil sur l'entropie RGB, réglé sur l'entraînement ;
- une borne haute : un oracle qui n'allume le SWIR que quand il corrige le RGB ;
- l'export des résultats (JSON) et des matrices de confusion (CSV) au format
  attendu par la partie 2 (`wastesim.perception.ConfusionClassifier`).
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold

RACINE = Path(__file__).resolve().parent.parent
DONNEES_PAR_DEFAUT = RACINE / "data" / "objects.csv"
SORTIES_PAR_DEFAUT = Path(__file__).resolve().parent / "results"

RGB_COLS = [
    "r_mean", "r_std",
    "g_mean", "g_std",
    "b_mean", "b_std",
    "area_px", "bbox_h", "bbox_w",
]
SPEC_COLS = [f"band{i:02d}" for i in range(27)] + ["spec_std_mean"]
ALL_COLS = RGB_COLS + SPEC_COLS

# Noms de classes attendus par la partie 2, et ordre de ses colonnes.
NOMS_PARTIE2 = {"trash_bag": "bag"}
ORDRE_PARTIE2 = ["film", "basket", "cardboard", "video_tape", "filament", "bag"]


# 1. Données et classifieurs RGB / spectre --------------------------------------
def charger(chemin):
    df = pd.read_csv(chemin)
    classes = sorted(df["class_name"].unique())
    label_map = {c: i for i, c in enumerate(classes)}
    df["label"] = df["class_name"].map(label_map)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return classes, train_df, test_df


def foret(n_estimators):
    return RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced", random_state=42, n_jobs=-1
    )


def get_stats(probs):
    p_clip = np.clip(probs, 1e-12, 1.0)
    k = probs.shape[1]
    entropy = -np.sum(p_clip * np.log(p_clip), axis=1) / np.log(k)
    max_p = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    return max_p, entropy, pred


def predictions_hors_echantillon(train_df, y_tr, n_classes, n_estimators):
    """Prédictions OOF sur l'entraînement, groupées par scène, pour que l'agent
    n'apprenne pas sur des probabilités trop confiantes."""
    gkf = GroupKFold(n_splits=5)
    probs_rgb_oof = np.zeros((len(train_df), n_classes))
    probs_spec_oof = np.zeros((len(train_df), n_classes))
    for tr_idx, va_idx in gkf.split(train_df, y_tr, groups=train_df["scene"]):
        m_rgb = foret(n_estimators)
        m_rgb.fit(train_df.loc[tr_idx, RGB_COLS], y_tr[tr_idx])
        probs_rgb_oof[va_idx] = m_rgb.predict_proba(train_df.loc[va_idx, RGB_COLS])

        m_spec = foret(n_estimators)
        m_spec.fit(train_df.loc[tr_idx, ALL_COLS], y_tr[tr_idx])
        probs_spec_oof[va_idx] = m_spec.predict_proba(train_df.loc[va_idx, ALL_COLS])
    return probs_rgb_oof, probs_spec_oof


def build_obs(df_sub, maxp, ent, pred_rgb, n_classes, area_mean, area_std):
    area_norm = (np.log1p(df_sub["area_px"].values) - area_mean) / area_std
    pred_norm = pred_rgb / max(n_classes - 1, 1)
    return np.column_stack([ent, maxp, area_norm, pred_norm]).astype(np.float32)


# 2. Environnement Gymnasium : 1 étape = 1 objet, action 0 = RGB, 1 = spectre ----
class ActiveSensingEnv(gym.Env):

    def __init__(self, X_obs, pred_rgb, pred_spec, y_true, swir_cost=0.20):
        super().__init__()
        self.X_obs = X_obs
        self.pred_rgb = pred_rgb
        self.pred_spec = pred_spec
        self.y_true = y_true
        self.swir_cost = swir_cost
        self.idx = 0

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(4,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = int(self.np_random.integers(0, len(self.y_true)))
        return self.X_obs[self.idx], {}

    def step(self, action):
        final_pred = (
            self.pred_spec[self.idx] if action == 1 else self.pred_rgb[self.idx]
        )
        cost = self.swir_cost if action == 1 else 0.0
        cls_reward = 1.0 if final_pred == self.y_true[self.idx] else -1.0
        reward = float(cls_reward - cost)

        obs = self.X_obs[self.idx].copy()
        return obs, reward, True, False, {}


# 3. Références sans RL et mesures ----------------------------------------------
def mesures(y, pred, swir_used):
    return {
        "acc": float(accuracy_score(y, pred)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "swir_pct": float(100 * np.mean(swir_used)),
    }


def seuil_entropie(ent_tr, pred_rgb_tr, pred_spec_tr, y_tr, cost):
    """Règle simple : SWIR si l'entropie RGB dépasse tau. tau maximise la même
    récompense moyenne que l'agent, sur les prédictions OOF d'entraînement."""
    ok_rgb = np.where(pred_rgb_tr == y_tr, 1.0, -1.0)
    ok_spec = np.where(pred_spec_tr == y_tr, 1.0, -1.0) - cost
    candidats = np.unique(np.concatenate([[-np.inf, np.inf], np.quantile(ent_tr, np.linspace(0, 1, 201))]))
    meilleur_tau, meilleure_recompense = np.inf, -np.inf
    for tau in candidats:
        swir = ent_tr > tau
        r = float(np.mean(np.where(swir, ok_spec, ok_rgb)))
        if r > meilleure_recompense + 1e-12:
            meilleur_tau, meilleure_recompense = tau, r
    return float(meilleur_tau), meilleure_recompense


def matrice_confusion_csv(y_true, y_pred, classes, chemin):
    """Matrice de confusion en % par ligne (vraie classe), au format de la partie 2 :
    première cellule 'vraie\\predite', puis une colonne par classe prédite."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes))).astype(float)
    lignes = cm.sum(axis=1, keepdims=True)
    pct = np.divide(100 * cm, lignes, out=np.zeros_like(cm), where=lignes > 0)
    noms = [NOMS_PARTIE2.get(c, c) for c in classes]
    ordre = [noms.index(c) for c in ORDRE_PARTIE2] if sorted(noms) == sorted(ORDRE_PARTIE2) else list(range(len(noms)))
    tableau = pd.DataFrame(pct[np.ix_(ordre, ordre)].round(1),
                           index=[noms[i] for i in ordre], columns=[noms[i] for i in ordre])
    tableau.index.name = "vraie\\predite"
    tableau.to_csv(chemin)
    return cm.astype(int).tolist()


def ligne(nom, m, extra=""):
    return (f"{nom:<17}| Acc: {m['acc']:.3f} | BalAcc: {m['bal_acc']:.3f} | "
            f"MacroF1: {m['macro_f1']:.3f} | Spectre: {m['swir_pct']:.1f}%{extra}")


# 4. Programme principal ----------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=DONNEES_PAR_DEFAUT,
                   help="chemin de objects.csv (défaut : data/objects.csv à la racine du dépôt)")
    p.add_argument("--cost", type=float, default=0.10, help="coût du SWIR dans la récompense (défaut 0,10)")
    p.add_argument("--timesteps", type=int, default=60_000, help="pas d'entraînement PPO (défaut 60 000)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42],
                   help="graines PPO ; la première sert aux sorties détaillées (défaut : 42)")
    p.add_argument("--n-estimators", type=int, default=200, help="arbres par forêt (défaut 200)")
    p.add_argument("--out", type=Path, default=SORTIES_PAR_DEFAUT, help="dossier des résultats")
    return p.parse_args(argv)


def main(argv=None):
    from stable_baselines3 import PPO  # import tardif : --help reste rapide

    args = parse_args(argv)
    classes, train_df, test_df = charger(args.data)
    n_classes = len(classes)
    y_tr = train_df["label"].values
    y_test = test_df["label"].values

    clf_rgb = foret(args.n_estimators).fit(train_df[RGB_COLS], y_tr)
    clf_spec = foret(args.n_estimators).fit(train_df[ALL_COLS], y_tr)

    probs_rgb_oof, probs_spec_oof = predictions_hors_echantillon(train_df, y_tr, n_classes, args.n_estimators)
    maxp_tr, ent_tr, pred_rgb_tr = get_stats(probs_rgb_oof)
    _, _, pred_spec_tr = get_stats(probs_spec_oof)
    maxp_te, ent_te, pred_rgb_te = get_stats(clf_rgb.predict_proba(test_df[RGB_COLS]))
    _, _, pred_spec_te = get_stats(clf_spec.predict_proba(test_df[ALL_COLS]))

    log_area_tr = np.log1p(train_df["area_px"].values)
    area_mean, area_std = log_area_tr.mean(), log_area_tr.std() + 1e-8
    X_tr_rl = build_obs(train_df, maxp_tr, ent_tr, pred_rgb_tr, n_classes, area_mean, area_std)
    X_te_rl = build_obs(test_df, maxp_te, ent_te, pred_rgb_te, n_classes, area_mean, area_std)

    # Agent PPO, une fois par graine
    par_graine = []
    for seed in args.seeds:
        env_train = ActiveSensingEnv(X_tr_rl, pred_rgb_tr, pred_spec_tr, y_tr, swir_cost=args.cost)
        model_rl = PPO("MlpPolicy", env_train, verbose=0, seed=seed)
        model_rl.learn(total_timesteps=args.timesteps)
        actions = np.array([int(model_rl.predict(X_te_rl[i], deterministic=True)[0])
                            for i in range(len(test_df))])
        par_graine.append((seed, actions))

    actions_te = par_graine[0][1]
    pred_rl_te = np.where(actions_te == 1, pred_spec_te, pred_rgb_te)
    m_rgb = mesures(y_test, pred_rgb_te, np.zeros(len(y_test)))
    m_rl = mesures(y_test, pred_rl_te, actions_te == 1)
    m_spec = mesures(y_test, pred_spec_te, np.ones(len(y_test)))

    print(f"\n=== COMPARAISON SUR TEST ({len(test_df)} objets) ===")
    print(ligne("Toujours RGB", m_rgb))
    print(ligne("Agent RL (PPO)", m_rl))
    print(ligne("Toujours Spectre", m_spec))
    entropies = {}
    if np.any(actions_te == 0):
        entropies["rl_garde_rgb"] = float(np.mean(ent_te[actions_te == 0]))
        print("Entropie RGB moyenne quand RL garde RGB (0)   :", round(entropies["rl_garde_rgb"], 3))
    if np.any(actions_te == 1):
        entropies["rl_active_spectre"] = float(np.mean(ent_te[actions_te == 1]))
        print("Entropie RGB moyenne quand RL active Spectre(1):", round(entropies["rl_active_spectre"], 3))

    # Références ajoutées : seuil sur l'entropie et oracle
    tau, _ = seuil_entropie(ent_tr, pred_rgb_tr, pred_spec_tr, y_tr, args.cost)
    swir_seuil = ent_te > tau
    pred_seuil = np.where(swir_seuil, pred_spec_te, pred_rgb_te)
    m_seuil = mesures(y_test, pred_seuil, swir_seuil)
    swir_oracle = (pred_rgb_te != y_test) & (pred_spec_te == y_test)
    pred_oracle = np.where(swir_oracle, pred_spec_te, pred_rgb_te)
    m_oracle = mesures(y_test, pred_oracle, swir_oracle)
    print("\n--- Références sans RL ---")
    print(ligne("Seuil entropie", m_seuil, f" | tau = {tau:.3f}"))
    print(ligne("Oracle (borne)", m_oracle))

    resume_graines = None
    if len(par_graine) > 1:
        par = []
        for seed, actions in par_graine:
            pred = np.where(actions == 1, pred_spec_te, pred_rgb_te)
            par.append({"seed": seed, **mesures(y_test, pred, actions == 1)})
        resume_graines = {
            "par_graine": par,
            "moyenne": {k: float(np.mean([p[k] for p in par])) for k in ("acc", "bal_acc", "macro_f1", "swir_pct")},
            "ecart_type": {k: float(np.std([p[k] for p in par])) for k in ("acc", "bal_acc", "macro_f1", "swir_pct")},
        }
        print(f"\n--- Agent RL sur {len(par)} graines (moyenne ± écart-type) ---")
        for k, nom in (("acc", "Acc"), ("bal_acc", "BalAcc"), ("macro_f1", "MacroF1"), ("swir_pct", "Spectre %")):
            print(f"{nom:<10}: {resume_graines['moyenne'][k]:.3f} ± {resume_graines['ecart_type'][k]:.3f}")

    # Exports
    args.out.mkdir(parents=True, exist_ok=True)
    suffixe = f"cost{args.cost:g}"
    comptes = {}
    for nom, pred in (("rgb", pred_rgb_te), ("rl", pred_rl_te), ("spectre", pred_spec_te), ("seuil", pred_seuil)):
        comptes[nom] = matrice_confusion_csv(y_test, pred, classes, args.out / f"confusion_{nom}_{suffixe}.csv")
    resultats = {
        "cost": args.cost, "timesteps": args.timesteps, "seeds": args.seeds,
        "n_train": int(len(train_df)), "n_test": int(len(test_df)), "classes": classes,
        "strategies": {"toujours_rgb": m_rgb, "agent_rl": m_rl, "toujours_spectre": m_spec,
                       "seuil_entropie": {**m_seuil, "tau": tau}, "oracle": m_oracle},
        "entropie_rgb_moyenne": entropies,
        "matrices_confusion_comptes": comptes,
    }
    if resume_graines:
        resultats["agent_rl_graines"] = resume_graines
    with open(args.out / f"metrics_{suffixe}.json", "w", encoding="utf8") as f:
        json.dump(resultats, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats et matrices de confusion écrits dans {args.out}")
    return resultats


if __name__ == "__main__":
    main()
