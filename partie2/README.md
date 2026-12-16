# Robot de tri : interception de déchets sur convoyeur (MuJoCo)

**Partie 2 du projet « Advanced AI » : physical AI.**
Un bras UR5e muni d'une ventouse attrape des déchets **en mouvement** sur un tapis roulant et les
dépose dans le bac correspondant à leur classe. Les déchets simulés reprennent les tailles, formes
et couleurs d'objets réels annotés dans le jeu de données
[SpectralWaste](https://zenodo.org/records/10880544) (usine de tri de plastiques).

![démo](results/demo.gif)

> Partie 1 du projet ([`../partie1`](../partie1)) : un agent RL qui décide quand activer la caméra
> hyperspectrale. Les deux parties se branchent par la **classe prédite** de chaque déchet
> (voir [Lien avec la partie 1](#lien-avec-la-partie-1)).

---

## Ce qui a été construit

| Brique | Fichier | Rôle |
|---|---|---|
| Scène | `src/wastesim/scene.py` | Bras UR5e (MuJoCo Menagerie) + ventouse, tapis de 2,6 m, 3 bacs (plastique, carton, bourrage) |
| Catalogue de déchets | `src/wastesim/catalog.py`, `data/waste_catalog.csv` | 2 930 objets réels de SpectralWaste → dimensions, masse, forme, couleur |
| Convoyeur | `src/wastesim/conveyor.py` | Entraînement des déchets par le tapis (force de traction bornée par le frottement) |
| Ventouse | `src/wastesim/gripper.py` | Prise par le vide avec **force de maintien limitée** selon la qualité d'étanchéité |
| Perception | `src/wastesim/perception.py` | Caméra simulée : bruit, latence, estimation de vitesse, classifieur (branchable sur la partie 1) |
| Cinématique inverse | `src/wastesim/ik.py` | Moindres carrés amortis, ventouse toujours verticale |
| Contrôleur | `src/wastesim/controller.py` | Machine à états d'interception (référence « classique ») |
| Épisode | `src/wastesim/sim.py` | Arrivée des déchets, boucle de contrôle à 100 Hz, bilan par déchet |
| Environnement RL | `src/wastesim/env.py` | Environnement Gymnasium : l'agent règle chaque saisie |
| Scripts | `scripts/` | benchmark, vidéo, visualiseur interactif, entraînement PPO |

### Le contrôleur d'interception

```mermaid
stateDiagram-v2
    [*] --> HOME
    HOME --> APPROACH : déchet atteignable choisi
    APPROACH --> TRACK : au-dessus du déchet
    TRACK --> DESCEND : suivi stable (< 1,2 cm)
    DESCEND --> LIFT : contact / ventouse au tapis
    LIFT --> TRANSPORT : déchet tenu
    LIFT --> RETURN : prise ratée
    TRANSPORT --> RELEASE : au-dessus du bon bac, immobile
    TRANSPORT --> RETURN : déchet tombé
    RELEASE --> RETURN
    RETURN --> HOME
```

1. **Prédire le rendez-vous.** La perception estime position et vitesse du déchet (régression sur
   les dernières mesures). On cherche le plus petit délai *T* tel que le bras puisse être au-dessus du
   déchet à *t + T*, dans la fenêtre atteignable (x ∈ [-0,42 ; 0,42] m).
2. **Suivre puis descendre.** Le bras se cale au-dessus du déchet, le suit à la vitesse du tapis,
   puis descend sans cesser de le suivre, vide activé.
3. **Transporter.** Les grands déplacements vers les bacs sont interpolés dans l'espace des
   articulations (pas de passage près de la base, où le bras est en singularité), plus lentement
   pour les déchets lourds, et le lâcher n'a lieu qu'une fois le déchet stabilisé.

Deux corrections de commande indispensables : une **anticipation en vitesse** (les servos de
position du UR5e ont 0,2 s de retard sur une rampe, soit 5 cm de retard à 0,25 m/s) et une
**correction intégrale** (affaissement dû à la gravité).

### Modèle de ventouse

La ventouse tient un déchet tant que l'effort dans la liaison reste inférieur à
`50 N × qualité d'étanchéité`, où la qualité dépend :
- de la **matière** (film 0,9 ; sac 0,65 ; carton 0,55, poreux…),
- de la **couverture** : un filament de 8 mm couvre mal une ventouse de 50 mm,
- du **centrage** : une prise décalée sur un objet étroit fuit.

---

## Comment le lancer

```bash
git clone https://github.com/Turef44/waste-sorting-ai.git && cd waste-sorting-ai/partie2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_assets.py          # télécharge le modèle du UR5e (une seule fois, ~30 Mo)
python -m pytest -q                     # 6 tests, ~5 s
```

| Commande | Résultat |
|---|---|
| `mjpython scripts/run_viewer.py` (Mac) / `python scripts/run_viewer.py` (Linux, Windows) | Fenêtre 3D interactive |
| `python scripts/record_demo.py --speed 0.25 --objects 6` | Vidéo `results/demo.mp4` |
| `python scripts/benchmark.py --quick` (1 min) ou sans `--quick` (6 min) | Tableaux et graphiques dans `results/` |
| `python scripts/train_rl.py --eval-only` | Score du contrôleur classique dans l'environnement RL |
| `pip install stable-baselines3 && python scripts/train_rl.py --steps 20000` | Entraînement PPO (~1 h 30 sur un portable) |

Linux sans écran : préfixer par `MUJOCO_GL=egl`. Testé avec MuJoCo 3.x / 4.x et Python 3.10–3.13.

---

## Résultats

Contrôleur classique, 10 épisodes de 6 déchets par condition (600 à 1 200 déchets simulés).
Sauf mention contraire : tapis à 0,25 m/s, un déchet toutes les 4 s, perception parfaite.

![benchmark](results/benchmark.png)

| Condition | Valeurs testées | Trié dans le bon bac | Saisi |
|---|---|---|---|
| Vitesse du tapis (m/s) | 0,15 / 0,25 / 0,35 / 0,5 | 90 % / 85 % / 75 % / 73 % | 90 % / 85 % / 75 % / 73 % |
| Intervalle entre déchets (s) | 2,5 / 3 / 4 / 5 | 63 % / 72 % / 85 % / 97 % | 63 % / 72 % / 85 % / 97 % |
| Bruit de position (cm) | 0 / 0,5 / 1 / 2 | 85 % / 83 % / 82 % / 67 % | 85 % / 83 % / 82 % / 67 % |
| Latence non compensée, tapis 0,5 m/s (s) | 0 / 0,05 / 0,1 / 0,2 | 73 % / 73 % / 73 % / 48 % | 73 % / 73 % / 73 % / 48 % |
| Erreur de classification | 0 % / 10 % / 20 % / 30 % | 85 % / 80 % / 72 % / 60 % | 85 % / 87 % / 85 % / 85 % |

**Lecture :**
- **Quand le bras a le temps, presque tout est trié** : 97 % avec un déchet toutes les 5 s.
- **Le facteur limitant est la cadence**, pas la précision : un cycle complet (attente du déchet
  comprise) dure ~3,7 s. Quand les déchets arrivent plus vite, le bras est occupé et laisse passer
  les suivants : 63 % de tri correct avec un déchet toutes les 2,5 s.
- **La vitesse du tapis** réduit le temps passé dans la fenêtre de prise (1,7 s à 0,5 m/s).
- **La précision de localisation compte à partir de ~2 cm** de bruit, surtout pour les objets fins.
- **Une latence non compensée** décale la prise de *vitesse × latence*. Jusqu'à 0,1 s, la ventouse
  retombe encore sur le déchet ; à 0,2 s (10 cm d'écart à 0,5 m/s), le tri correct passe de 73 % à 48 %.
  Horodater les images à la prise de vue, et non à leur réception, supprime complètement l'effet.
- **Les erreurs de classification se propagent directement** : le déchet est bien saisi, mais
  déposé dans le mauvais bac. C'est le lien avec la partie 1 : chaque point de précision du
  classifieur RGB/hyperspectral se retrouve dans la pureté du tri.

---

## Ce qui marche / ce qui ne marche pas

**Marche**
- Interception de déchets en mouvement jusqu'à 0,5 m/s, avec suivi et prise par le vide.
- 6 classes de déchets aux dimensions réalistes (issues de SpectralWaste), objets fins compris.
- Échecs physiques réalistes : déchet trop lourd ou mal centré qui se décroche, prise ratée,
  déchet laissé passer.
- Benchmark reproductible (graine aléatoire fixée) et environnement Gymnasium prêt pour le RL.

**Ne marche pas / limites connues**
- **Déchets rigides.** Les films et sacs sont modélisés comme des boîtes et ellipsoïdes rigides.
  MuJoCo sait simuler des objets déformables, mais beaucoup plus lentement.
- **Perception simulée.** La position vient du simulateur, avec bruit et latence ajoutés. Aucune
  image n'est traitée dans la boucle (c'est le rôle de la partie 1).
- **Pas d'amas de déchets.** Les déchets arrivent un par un, sans se chevaucher, contrairement à
  une vraie ligne de tri.
- **Cadence d'un cobot, pas d'un robot de tri industriel.** Un UR5e fait ~1 saisie toutes les 3 à
  4 s ; un robot delta industriel fait 60 à 80 saisies par minute.
- **Convoyeur et ventouse simplifiés.** Le tapis entraîne les déchets par une force (MuJoCo n'a
  pas de convoyeur natif). La ventouse est une liaison rigide qui casse au-delà d'une force seuil.
- **Échelle supposée.** On suppose qu'une image SpectralWaste (256 px) couvre ~45 cm de tapis.
- **RL : environnement et script prêts, pas encore de résultat.** Un essai de 512 pas confirme
  que la chaîne fonctionne, mais un entraînement utile demande ~20 000 pas (~1 h 30).

---

## Phase RL (en cours)

Plutôt que de réapprendre toute la commande du bras, l'agent garde la machine à états du
contrôleur classique et **règle chaque saisie** selon le déchet qu'il observe :

| | Contenu |
|---|---|
| Observation (14) | position et vitesse prédites, temps restant avant la sortie de la fenêtre, longueur, largeur, vitesse du tapis, classe prédite (one-hot) |
| Action (6, dans [-1, 1]) | décalage x/y du point de prise, anticipation, hauteur de survol, vitesse de descente, tolérance de suivi |
| Récompense | +1 bon bac, -0,5 mauvais bac, -1 raté ou tombé, -0,02 par seconde |

L'action nulle redonne exactement le contrôleur classique : c'est la référence à battre.
On attend surtout des gains là où la référence échoue : tapis rapide, objets fins, bruit de perception.

Pistes suivantes : laisser l'agent choisir **quel déchet prendre** (ordre de saisie, pour la
cadence), ou apprendre la commande bas niveau (vitesse de la ventouse) avec SAC.

---

## Lien avec la partie 1

Chaque déchet reçoit une classe prédite au moment où la caméra le voit. Par défaut, c'est la vraie
classe (ou une erreur aléatoire avec `class_error`). Pour brancher la partie 1, on lui fait
exporter une matrice de confusion en CSV ; le script de la partie 1 les écrit dans
`../partie1/results/confusion_<stratégie>_cost<c>.csv` :

```csv
vraie\predite,film,basket,cardboard,video_tape,filament,bag
film,90,2,1,0,0,7
...
```

```python
from wastesim.perception import ConfusionClassifier
from wastesim.sim import Episode, EpisodeConfig

clf = ConfusionClassifier("../partie1/results/confusion_rl_cost0.1.csv")
rows = Episode(EpisodeConfig(belt_speed=0.25), classifier=clf).run()
```

On peut alors comparer, en bout de chaîne, la pureté du tri obtenue avec « RGB seul »,
« hyperspectral toujours » et « agent d'active sensing ».

---

## Organisation du code

```
waste-picking-sim/
├── src/wastesim/        # le simulateur (scène, convoyeur, ventouse, perception, contrôleur, env RL)
├── scripts/             # fetch_assets, benchmark, record_demo, run_viewer, train_rl, build_catalog
├── data/                # waste_catalog.csv (dérivé de SpectralWaste)
├── results/             # vidéo, gif, graphiques et CSV du benchmark
├── tests/               # pytest
└── assets/ur5e/         # modèle du robot (téléchargé, non versionné)
```

`data/waste_catalog.csv` est produit par `scripts/build_catalog.py` à partir du fichier
`objects.csv` de la version réduite de SpectralWaste préparée pour le projet.

## Crédits

- Modèle du bras : [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), UR5e (licence BSD-3-Clause).
- Données : Casao et al., *SpectralWaste Dataset: Multimodal Data for Waste Sorting Automation*, IROS 2024.
- Simulateur : [MuJoCo](https://mujoco.org).
