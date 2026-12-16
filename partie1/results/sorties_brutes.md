# Sorties brutes de la partie 1

Sorties du script d'origine (`RL.py`, aujourd'hui `active_sensing_rl.py`) sur les 580 objets de test,
avec PPO entraîné 60 000 pas, graine 42, pour trois coûts du SWIR. Reprises telles quelles
(document « RL_different_costs » de l'équipe). Le tableau `resultats_couts.csv` en est la version propre.

## Coût 0,05

```
=== COMPARAISON SUR TEST (580 objets) ===
Toujours RGB     | Acc: 0.733 | BalAcc: 0.610 | MacroF1: 0.609 | Spectre: 0.0%
Agent RL (PPO)   | Acc: 0.814 | BalAcc: 0.739 | MacroF1: 0.731 | Spectre: 66.6%
Toujours Spectre | Acc: 0.833 | BalAcc: 0.793 | MacroF1: 0.756 | Spectre: 100.0%
Entropie RGB moyenne quand RL garde RGB (0)   : 0.408
Entropie RGB moyenne quand RL active Spectre(1): 0.494
```

## Coût 0,1

```
=== COMPARAISON SUR TEST (580 objets) ===
Toujours RGB     | Acc: 0.733 | BalAcc: 0.610 | MacroF1: 0.609 | Spectre: 0.0%
Agent RL (PPO)   | Acc: 0.819 | BalAcc: 0.732 | MacroF1: 0.748 | Spectre: 34.0%
Toujours Spectre | Acc: 0.833 | BalAcc: 0.793 | MacroF1: 0.756 | Spectre: 100.0%
Entropie RGB moyenne quand RL garde RGB (0)   : 0.363
Entropie RGB moyenne quand RL active Spectre(1): 0.664
```

## Coût 0,2

```
=== COMPARAISON SUR TEST (580 objets) ===
Toujours RGB     | Acc: 0.733 | BalAcc: 0.610 | MacroF1: 0.609 | Spectre: 0.0%
Agent RL (PPO)   | Acc: 0.802 | BalAcc: 0.694 | MacroF1: 0.711 | Spectre: 21.0%
Toujours Spectre | Acc: 0.833 | BalAcc: 0.793 | MacroF1: 0.756 | Spectre: 100.0%
Entropie RGB moyenne quand RL garde RGB (0)   : 0.394
Entropie RGB moyenne quand RL active Spectre(1): 0.732
```
