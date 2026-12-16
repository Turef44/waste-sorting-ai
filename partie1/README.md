# Partie 1 : active sensing par apprentissage par renforcement

Un agent PPO décide, objet par objet, s'il garde la classe prédite par la caméra RGB ou s'il
active la caméra hyperspectrale (SWIR), qui coûte `c` dans la récompense. Présentation complète,
résultats et limites : [README principal](../README.md#3-partie-1--un-agent-choisit-son-capteur).

## Lancer

Depuis la racine du dépôt, avec `data/objects.csv` en place (voir [data/README.md](../data/README.md)) :

```bash
pip install -r partie1/requirements.txt
python partie1/active_sensing_rl.py --cost 0.1                       # ≈ 1 à 2 min sur un portable
python partie1/active_sensing_rl.py --cost 0.1 --seeds 42 43 44 45 46  # variance entre graines
python -m pytest partie1/tests -q                                     # 3 tests, ≈ 10 s, données synthétiques
```

| Option | Défaut | Rôle |
|---|---|---|
| `--data` | `data/objects.csv` | chemin du fichier d'objets |
| `--cost` | `0.10` | coût du SWIR dans la récompense |
| `--timesteps` | `60000` | pas d'entraînement PPO |
| `--seeds` | `42` | une ou plusieurs graines PPO ; la première sert aux sorties détaillées |
| `--n-estimators` | `200` | arbres par forêt aléatoire |
| `--out` | `partie1/results/` | dossier des résultats |

## Ce que le script affiche et écrit

- Le tableau de comparaison sur le test (toujours RGB, agent PPO, toujours spectre), au même
  format que le script d'origine, et l'entropie RGB moyenne selon la décision de l'agent.
- Deux références sans RL : un **seuil sur l'entropie RGB** réglé sur l'entraînement pour la même
  récompense que l'agent, et un **oracle** qui n'allume le SWIR que lorsqu'il corrige le RGB
  (borne haute).
- `results/metrics_cost<c>.json` : toutes les mesures, et la moyenne ± écart-type si plusieurs graines.
- `results/confusion_<strategie>_cost<c>.csv` : matrices de confusion en % par vraie classe
  (`rgb`, `rl`, `spectre`, `seuil`), au format lu par la partie 2 (`ConfusionClassifier`).

## Fichiers

| Fichier | Contenu |
|---|---|
| `active_sensing_rl.py` | classifieurs, environnement Gymnasium, PPO, références, exports |
| `results/resultats_couts.csv` | résultats rapportés pour les coûts 0,05, 0,1 et 0,2 |
| `results/sorties_brutes.md` | sorties brutes correspondantes |
| `tests/test_active_sensing.py` | récompense, seuil, chaîne complète sur données synthétiques |

Le premier commit du dépôt contient le script d'origine (`RL.py`), tel qu'écrit avant sa reprise ;
la version actuelle redonne les mêmes résultats pour les mêmes données et la même graine (vérifié
sur des données synthétiques).
