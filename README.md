<p align="center"><img src="docs/brand/banniere.png" alt="triage : voir juste assez, trier juste" width="100%"></p>

# triage : le bon capteur au bon moment, puis le bon geste

**Projet de groupe de l'électif Advanced AI, X-HEC 2026** · Arthur Seiller · Elena Rabadeux · Victoire Basse

Dans un centre de tri, une caméra couleur voit la forme d'un déchet, pas sa matière. Une caméra
hyperspectrale voit la matière, mais coûte cher et produit des données lourdes. **triage** (le tri,
et l'art de décider où dépenser une ressource rare) répond à deux questions, une par partie :

1. **Quand vaut-il la peine d'allumer la caméra hyperspectrale ?** Un agent d'apprentissage par
   renforcement (PPO) décide, objet par objet, s'il se contente de la caméra RGB ou s'il active la
   caméra hyperspectrale SWIR. → [`partie1/`](partie1/)
2. **Comment attraper ensuite le déchet qui avance ?** Dans le simulateur MuJoCo, un bras UR5e muni
   d'une ventouse intercepte les déchets sur un tapis roulant et les dépose dans le bac de leur
   classe. → [`partie2/`](partie2/)

Les deux parties se branchent par une seule information, **la classe prédite de chaque déchet** :
une erreur de la partie 1 devient, dans la partie 2, un déchet bien attrapé mais déposé dans le
mauvais bac. Nous avons mesuré cet effet de bout en bout, en simulation. → [`lien/`](lien/)

![Démo de la partie 2 : le bras trie 6 déchets sur 6](partie2/results/demo.gif)

## Les résultats en bref

| | Résultat principal | Conditions |
|---|---|---|
| **Partie 1** | L'agent n'allume le SWIR que sur **34 %** des objets et atteint **0,819** de précision, contre 0,733 en RGB seul et 0,833 en SWIR permanent : **86 % du gain** pour un tiers de l'usage du capteur. | 580 objets de test, coût du SWIR 0,1, une seule graine |
| **Partie 2** | Le contrôleur classique trie **97 %** des déchets dans le bon bac quand le bras a le temps. **La cadence**, pas la précision, est le facteur limitant. | Simulation, un déchet toutes les 5 s, tapis à 0,25 m/s |
| **De bout en bout** | Dans le bon bac : **67,0 %** en RGB seul, **71,5 %** avec l'agent, 72,5 % en SWIR permanent. L'agent apporte **+4,5 points** (IC 95 % : +2,7 à +6,5) ; le SWIR partout, un point de plus. | Simulation, 600 déchets par stratégie, erreurs de classe tirées au hasard |

Slides de la soutenance : [`docs/soutenance.pdf`](docs/soutenance.pdf) (source : [`docs/slides/`](docs/slides/)).

**Récupérer le code**, puis suivre la section « Lancer » de chaque partie
([partie 1](#lancer), [partie 2](#lancer-1), [bout en bout](#lancer-2)) :

```bash
git clone https://github.com/Turef44/waste-sorting-ai.git
cd waste-sorting-ai
python -m venv .venv && source .venv/bin/activate    # Windows : .venv\Scripts\activate
```

## Sommaire

1. [Le problème](#1-le-problème)
2. [Les données : SpectralWaste](#2-les-données--spectralwaste)
3. [Partie 1 : un agent choisit son capteur](#3-partie-1--un-agent-choisit-son-capteur)
4. [Partie 2 : un bras robot trie les déchets en mouvement](#4-partie-2--un-bras-robot-trie-les-déchets-en-mouvement)
5. [Le lien entre les deux parties, de bout en bout](#5-le-lien-entre-les-deux-parties-de-bout-en-bout)
6. [Ce qui marche, ce qui ne marche pas](#6-ce-qui-marche-ce-qui-ne-marche-pas)
7. [Organisation du dépôt](#7-organisation-du-dépôt)
8. [Équipe et méthode](#8-équipe-et-méthode)
9. [Sources](#9-sources)

---

## 1. Le problème

Les centres de tri doivent séparer des matières que l'œil, ou une caméra couleur, distingue mal : un
film plastique ressemble à un sac poubelle, un filament à une bande vidéo. La pression monte : le
règlement européen sur les emballages (PPWR) impose à partir de 2030 une part minimale de plastique
recyclé dans les emballages, de 10 à 35 % selon la catégorie, et seul le plastique issu de déchets
collectés compte ([Projet Celsius](https://projetcelsius.com/en/blog/ppwr-recycled-plastic-content-targets/)).
Le marché investit dans ce domaine : Greyparrot, qui place des caméras IA au-dessus des tapis de
tri, a levé 27 M$ en juillet 2026
([Kurrant](https://kurrant.com/kurrantly-news/greyparrot-raises-27m-series-b-to-scale-ai-waste-sorting-platform/)),
et AMP Robotics 91 M$ ([TechCrunch](https://techcrunch.com/?p=2926592)).

Une caméra hyperspectrale proche infrarouge (SWIR, 900 à 1 700 nm) voit la signature chimique de la
matière, mais elle coûte beaucoup plus cher qu'une caméra RGB et produit des données lourdes. Le tri
hyperspectral est déjà répandu en usine : **notre apport n'est pas le capteur, c'est la décision de
quand l'utiliser, puis le geste robotique qui suit.**

## 2. Les données : SpectralWaste

[SpectralWaste](https://arxiv.org/abs/2403.18033) (Casao et al., IROS 2024) rassemble des images
d'une vraie usine de tri espagnole, prises par une caméra RGB et une caméra hyperspectrale Specim
FX17 synchronisées au-dessus du tapis.

- **852 scènes annotées** : 514 d'entraînement, 167 de validation, 171 de test.
- Pour chaque scène : une image RGB 256 × 256, un cube hyperspectral de 224 bandes (900 à 1 700 nm)
  recalé sur l'image, et un masque de segmentation par pixel.
- **6 classes très déséquilibrées**, choisies parce qu'elles bloquent les machines ou ont de la valeur :

| Classe | Objets | Bac dans la partie 2 |
|---|---:|---|
| Bande vidéo | 1 153 | bourrage |
| Sac poubelle | 869 | plastique |
| Film | 346 | plastique |
| Panier | 340 | plastique |
| Filament | 158 | bourrage |
| Carton | 64 | carton |

**Allègement de 24 Go à 3 Go.** Toutes les scènes et la résolution sont gardées : 852 scènes, c'est
déjà peu, et les classes rares auraient disparu d'un sous-échantillon. Seul le spectre est
compressé : 4 bandes bruitées retirées à chaque bout, puis les 216 restantes moyennées par paquets
de 8, soit **27 bandes**. Contrôle : un classifieur (gradient boosting) entraîné sur des pixels
isolés atteint une précision équilibrée de 0,53 avec 224 bandes, **0,52 avec 27** et 0,39 avec 3.
La réduction ne coûte presque rien, et la chute à 3 bandes montre l'intérêt de l'hyperspectral. Ce
test reste rapide (200 scènes d'entraînement, 80 de test, des pixels isolés) et ne dit rien d'un
modèle de segmentation complet.

**`objects.csv`** résume chaque objet en une ligne : classe, scène, taille, couleur moyenne et
spectre moyen sur 27 bandes. Il compte 2 930 objets, contre 2 059 dans l'article, car un objet
partiellement caché y compte pour plusieurs morceaux. C'est l'entrée commune des deux parties ; la
partie 2 en versionne un extrait sans le spectre (`partie2/data/waste_catalog.csv`). Voir
[`data/README.md`](data/README.md).

---

## 3. Partie 1 : un agent choisit son capteur

### Ce qui a été construit

| Brique | Détail |
|---|---|
| Classifieur RGB | Forêt aléatoire (200 arbres, classes pondérées) sur 9 variables : couleur moyenne et dispersion par canal, surface, hauteur et largeur de la boîte englobante. |
| Classifieur RGB + spectre | La même forêt sur 37 variables : les 9 précédentes, les 27 bandes moyennes et la dispersion spectrale. C'est ce qu'apporte la caméra SWIR. |
| Prédictions hors échantillon | Sur l'entraînement, chaque objet reçoit les probabilités d'une forêt qui ne l'a pas vu (validation croisée en 5 plis, **groupée par scène**). Sinon, les probabilités seraient trop confiantes et l'agent apprendrait qu'il n'a jamais besoin du SWIR. |
| Environnement Gymnasium | Un épisode = un objet. **Observation** (4 nombres) : entropie normalisée de la prédiction RGB, probabilité maximale, taille de l'objet (log de la surface, normalisé), classe prédite par le RGB. **Action** : 0 = garder la classe RGB, 1 = allumer le SWIR et prendre la classe du second classifieur. **Récompense** : +1 si la classe finale est juste, −1 sinon, moins le coût *c* si le SWIR est allumé. |
| Agent | PPO (Stable-Baselines3, politique MLP par défaut), entraîné sur 60 000 objets tirés au hasard dans l'entraînement, graine 42. |
| Évaluation | Les 580 objets du split de test, jamais vus. Décision déterministe de l'agent, puis précision, précision équilibrée (moyenne des rappels des 6 classes) et macro-F1. |

Le coût a un sens concret : avec une récompense de +1 / −1, allumer le SWIR vaut la peine s'il
augmente la probabilité d'avoir juste d'au moins *c* / 2. À *c* = 0,1, il faut gagner 5 points.

### Résultats

![Précision et précision équilibrée selon la part des objets envoyés au SWIR](docs/figures/p1_compromis.png)

| Stratégie (580 objets de test) | Objets au SWIR | Précision | Précision équilibrée | Macro-F1 |
|---|---:|---:|---:|---:|
| Toujours RGB | 0 % | 0,733 | 0,610 | 0,609 |
| Agent RL, coût 0,2 | 21,0 % | 0,802 | 0,694 | 0,711 |
| **Agent RL, coût 0,1** | **34,0 %** | **0,819** | **0,732** | **0,748** |
| Agent RL, coût 0,05 | 66,6 % | 0,814 | 0,739 | 0,731 |
| Toujours SWIR | 100 % | 0,833 | 0,793 | 0,756 |

Sorties brutes : [`partie1/results/sorties_brutes.md`](partie1/results/sorties_brutes.md).

**Lecture.**

- **L'agent choisit mieux que le hasard.** Allumer le SWIR sur 34 % d'objets tirés au hasard
  donnerait en moyenne 0,767 de précision (la droite pointillée) ; l'agent atteint 0,819. Il récupère
  86 % de l'écart entre RGB seul et SWIR permanent en précision, et 95 % en macro-F1.
- **Il allume le SWIR quand le RGB doute.** À coût 0,1, l'entropie moyenne de la prédiction RGB vaut
  0,66 sur les objets où il allume le SWIR, contre 0,36 là où il garde le RGB (0 = certain,
  1 = au hasard). Plus le coût monte, plus il est sélectif : 67 % de SWIR à coût 0,05, 34 % à 0,1,
  21 % à 0,2.
- **Il favorise les classes fréquentes.** En précision équilibrée, il ne récupère que 67 % de
  l'écart. La récompense compte chaque objet pareil, donc l'agent optimise la précision globale :
  les classes rares (64 cartons, 158 filaments) pèsent peu.

**À garder en tête.**

- **Une seule graine par coût.** À coût 0,05, l'agent allume deux fois plus le SWIR qu'à 0,1 sans
  être plus précis : c'est probablement de la variance d'entraînement. Le script accepte maintenant
  plusieurs graines (`--seeds`).
- **Un épisode ne dure qu'un pas** : le problème est un bandit contextuel. PPO fonctionne, mais la
  référence naturelle est une règle simple, allumer le SWIR quand l'entropie RGB dépasse un seuil.
  Le script calcule cette référence (seuil réglé sur l'entraînement pour la même récompense) et un
  oracle qui sert de borne haute ; elles n'ont pas encore été lancées sur les vraies données.
- Les variables sont des moyennes par objet, calculées sur les masques annotés : il n'y a pas de
  segmentation dans la chaîne.

### Lancer

Prérequis : Python 3.10 ou plus récent, et `data/objects.csv` (voir [`data/README.md`](data/README.md)).

```bash
pip install -r partie1/requirements.txt
python partie1/active_sensing_rl.py --cost 0.1     # ≈ 1 à 2 min sur un portable
python -m pytest partie1/tests -q                   # 3 tests sur données synthétiques, ≈ 10 s
```

Le script affiche le tableau ci-dessus pour le coût choisi, puis les deux références, et écrit dans
`partie1/results/` un JSON de mesures et les matrices de confusion au format de la partie 2. Options
et détails : [`partie1/README.md`](partie1/README.md).

---

## 4. Partie 2 : un bras robot trie les déchets en mouvement

Documentation complète de la partie : [`partie2/README.md`](partie2/README.md).

### Ce qui a été construit

| Brique | Fichier (dans `partie2/`) | Rôle |
|---|---|---|
| Scène | `src/wastesim/scene.py` | Bras UR5e (MuJoCo Menagerie) avec ventouse, tapis de 2,6 m, 3 bacs : plastique, carton et « bourrage » (bandes vidéo et filaments) |
| Catalogue | `src/wastesim/catalog.py`, `data/waste_catalog.csv` | Chaque déchet reprend la taille, l'allongement et la couleur d'un des 2 930 objets réels ; masse et forme selon la classe |
| Convoyeur | `src/wastesim/conveyor.py` | MuJoCo n'a pas de tapis roulant : une force de traction, bornée par le frottement, entraîne les déchets |
| Ventouse | `src/wastesim/gripper.py` | Le déchet est fixé au contact et se décroche si l'effort dépasse 50 N × qualité d'étanchéité (matière, couverture de la ventouse de 50 mm, centrage) |
| Perception | `src/wastesim/perception.py` | Caméra simulée : bruit, latence, vitesse estimée par régression ; classe vraie, erronée au hasard, ou tirée d'une matrice de confusion |
| Cinématique inverse | `src/wastesim/ik.py` | Moindres carrés amortis, ventouse toujours verticale |
| Contrôleur | `src/wastesim/controller.py` | Machine à 8 états d'interception (ci-dessous) |
| Épisode | `src/wastesim/sim.py` | Arrivée des déchets, boucle de contrôle à 100 Hz, bilan par déchet |
| Environnement RL | `src/wastesim/env.py` | Environnement Gymnasium : l'agent règle chaque saisie (6 paramètres) |

**Le contrôleur d'interception.** Il prédit où sera le déchet quand le bras pourra y être
(régression sur les dernières mesures), se place au-dessus, le suit à la vitesse du tapis, ne
descend qu'une fois calé à moins de 1,2 cm, et continue de le suivre pendant la descente. Deux
corrections ont été indispensables : une **anticipation en vitesse**, car les servos du UR5e simulé
ont 0,2 s de retard sur une rampe (5 cm à 0,25 m/s), et une **correction intégrale** contre
l'affaissement dû à la gravité. Les grands déplacements vers les bacs passent par l'espace des
articulations, pour éviter la singularité près de la base.

```mermaid
stateDiagram-v2
    [*] --> Attente
    Attente --> Approche : déchet atteignable choisi
    Approche --> Suivi : au-dessus du déchet
    Suivi --> Descente : calé à moins de 1,2 cm
    Descente --> Levée : contact
    Levée --> Transport : déchet tenu
    Levée --> Retour : prise ratée
    Transport --> Lâcher : au-dessus du bon bac, immobile
    Transport --> Retour : déchet tombé
    Lâcher --> Retour
    Retour --> Attente
```

**Choix faits, avec leur raison.** MuJoCo plutôt que PyBullet ou Isaac Sim : standard de la
recherche, gratuit, tourne sur un portable (Isaac Sim demande une carte graphique). Une ventouse
plutôt qu'une pince à deux doigts : les robots de tri réels utilisent des ventouses, et le UR5e
existe prêt à l'emploi dans MuJoCo Menagerie. Un contrôleur classique d'abord, le RL ensuite : une
démo qui marche à coup sûr, et une référence chiffrée que le RL doit battre.

### Résultats

Contrôleur classique. Un paramètre varie à la fois autour de la référence (tapis à 0,25 m/s, un
déchet toutes les 4 s, perception parfaite) ; 10 épisodes de 6 déchets par condition.

![Part des déchets triés dans le bon bac selon cinq conditions](docs/figures/p2_benchmark.png)

| Condition | Valeurs testées | Trié dans le bon bac | Saisi |
|---|---|---|---|
| Vitesse du tapis (m/s) | 0,15 / 0,25 / 0,35 / 0,5 | 90 / 85 / 75 / 73 % | 90 / 85 / 75 / 73 % |
| Intervalle entre déchets (s) | 2,5 / 3 / 4 / 5 | 63 / 72 / 85 / 97 % | 63 / 72 / 85 / 97 % |
| Bruit de position (cm) | 0 / 0,5 / 1 / 2 | 85 / 83 / 82 / 67 % | 85 / 83 / 82 / 67 % |
| Latence non compensée, tapis à 0,5 m/s (s) | 0 / 0,05 / 0,1 / 0,2 | 73 / 73 / 73 / 48 % | 73 / 73 / 73 / 48 % |
| Erreur de classification | 0 / 10 / 20 / 30 % | 85 / 80 / 72 / 60 % | 85 / 87 / 85 / 85 % |

- **La cadence est le facteur limitant**, pas la précision. Un cycle complet, attente comprise, dure
  ≈ 3,7 s : avec un déchet toutes les 2,5 s, le bras est occupé et laisse passer les suivants.
- **La vitesse du tapis** réduit le temps passé dans la zone atteignable : 1,7 s à 0,5 m/s.
- **Le bruit de position** compte à partir de ≈ 2 cm, surtout pour les objets fins.
- **Une latence non compensée** décale la prise de vitesse × latence : sans effet jusqu'à 0,1 s,
  puis 73 % → 48 % à 0,2 s (10 cm d'écart à 0,5 m/s). Dater les images à la prise de vue, et non à
  leur réception, supprime l'effet.
- **Les erreurs de classification** ne changent pas la saisie, mais envoient le déchet dans le
  mauvais bac : c'est le pont vers la partie 1 (section 5).

Le contrôleur marche dans ces conditions : un déchet à la fois, des déchets rigides, un tapis entre
0,15 et 0,5 m/s, une position connue à ≈ 1 cm près, au moins 4 à 5 s entre deux déchets. En dehors,
il fonctionne mais rate une part croissante des déchets.

### Lancer

```bash
cd partie2
pip install -r requirements.txt
python scripts/fetch_assets.py                            # modèle du UR5e, une seule fois (~30 Mo)
python -m pytest -q                                       # 6 tests, ≈ 5 s
python scripts/record_demo.py --speed 0.25 --objects 6    # vidéo results/demo.mp4
python scripts/benchmark.py --quick                       # ≈ 1 min (≈ 6 min sans --quick)
python scripts/train_rl.py --eval-only                    # score du contrôleur dans l'environnement RL
```

Fenêtre 3D interactive : `mjpython scripts/run_viewer.py` sur Mac, `python scripts/run_viewer.py`
sous Linux et Windows. Linux sans écran : préfixer les commandes par `MUJOCO_GL=egl`. Vérifié dans ce
dépôt : `fetch_assets.py` puis les 6 tests passent avec MuJoCo 4.1 et Python 3.13.

---

## 5. Le lien entre les deux parties, de bout en bout

La partie 2 mesure ce que coûte une erreur de classe : le bras saisit le déchet, mais le dépose dans
le mauvais bac. [`lien/bout_en_bout.py`](lien/bout_en_bout.py) mesure l'effet de chaque stratégie
de la partie 1 sur le tri final : il fait tourner le simulateur de la partie 2 en donnant au robot,
pour chaque déchet, la classe que produirait cette stratégie.

- Chaque stratégie se trompe avec la probabilité 1 − précision mesurée sur le test de la partie 1 ;
  la mauvaise classe est tirée au hasard parmi les cinq autres.
- Les déchets suivent la répartition des classes du test de la partie 1, dans les conditions de
  référence de la partie 2 (tapis à 0,25 m/s, un déchet toutes les 4 s).
- 100 épisodes de 6 déchets par stratégie, **les mêmes pour toutes** : seule la classe donnée au
  robot change d'une stratégie à l'autre.

![Part des déchets dans le bon bac pour chaque stratégie de la partie 1](docs/figures/lien_bout_en_bout.png)

| Stratégie de la partie 1 | Erreur de classe | Objets au SWIR | Dans le bon bac | IC 95 % |
|---|---:|---:|---:|---|
| Classe toujours juste (plafond) | 0 % | | 82,5 % | 79,3 – 85,3 |
| Toujours RGB | 26,7 % | 0 % | 67,0 % | 63,1 – 70,6 |
| Agent RL, coût 0,2 | 19,8 % | 21 % | 70,8 % | 67,1 – 74,3 |
| **Agent RL, coût 0,1** | **18,1 %** | **34 %** | **71,5 %** | 67,8 – 75,0 |
| Agent RL, coût 0,05 | 18,6 % | 67 % | 71,3 % | 67,6 – 74,8 |
| Toujours SWIR | 16,7 % | 100 % | 72,5 % | 68,8 – 75,9 |

Comme toutes les stratégies voient les mêmes déchets, on les compare déchet par déchet
([`lien/ecarts.py`](lien/ecarts.py), intervalles par bootstrap sur les épisodes) :

| Comparaison | Écart dans le bon bac | IC 95 % |
|---|---:|---|
| Agent (coût 0,1) − RGB seul | **+4,5 points** | +2,7 à +6,5 |
| SWIR toujours − agent (coût 0,1) | +1,0 point | +0,2 à +2,0 |
| SWIR toujours − RGB seul | +5,5 points | +3,5 à +7,7 |
| Classe toujours juste − SWIR toujours | +10,0 points | +7,3 à +12,8 |

**Lecture.** L'agent récupère 4,5 des 5,5 points que le SWIR permanent gagne sur le RGB seul, en
n'allumant la caméra que sur un tiers des déchets. Même avec une classe toujours juste, 17,5 % des
déchets échappent au bon bac : ce sont ceux que le bras n'a pas eu le temps d'attraper, la cadence
de la partie 2.

**La limite.** Les erreurs sont tirées au hasard, pas selon la vraie matrice de confusion de chaque
stratégie. Dans cette simulation, 30 % des erreurs du RGB tombent quand même dans le bon bac (un
film pris pour un sac reste du plastique) ; les vraies confusions, souvent entre classes proches,
pourraient l'être davantage. La mesure exacte est prête : la partie 1 exporte ses matrices de
confusion, et le simulateur sait les lire.

### Lancer

Dépendances de la partie 2, plus `pandas` (déjà installé avec elle).

```bash
python lien/bout_en_bout.py                       # ≈ 4 min avec 4 cœurs ; écrit lien/results/
python lien/ecarts.py                             # écarts appariés entre stratégies
python lien/bout_en_bout.py --confusion           # avec les matrices exportées par la partie 1
```

---

## 6. Ce qui marche, ce qui ne marche pas

### Ce qui marche

- **Partie 1.** L'agent apprend le compromis attendu : à coût 0,1, 34 % d'objets au SWIR pour 86 %
  du gain de précision. Son comportement s'explique (il allume le SWIR quand le RGB doute), et le
  coût règle le compromis de façon prévisible : 21 %, 34 % puis 67 % de SWIR quand le coût baisse.
- **Partie 2.** Interception de déchets en mouvement jusqu'à 0,5 m/s, avec suivi et prise par le
  vide ; 97 % de tri correct quand le bras a le temps. Les échecs physiques sont réalistes : déchet
  trop lourd ou mal centré qui se décroche, prise ratée, déchet laissé passer.
- **De bout en bout.** La chaîne complète tourne : en simulation, l'agent fait passer de 67,0 % à
  71,5 % les déchets déposés dans le bon bac (+4,5 points, IC 95 % : +2,7 à +6,5), à un point du SWIR
  permanent.
- **Le dépôt.** Les deux parties partent des mêmes données réelles et se branchent par la classe
  prédite. Tests automatiques dans les deux parties (3 et 6), benchmark et simulation reproductibles
  (graines fixées).

### Ce qui ne marche pas, ou pas encore

- **Le bout en bout repose sur des erreurs tirées au hasard.** La simulation avec les vraies
  matrices de confusion de la partie 1 n'a pas encore été lancée : il faut d'abord relancer la
  partie 1 sur `objects.csv` pour les exporter.
- **Partie 1 : une évaluation incomplète.** Une seule graine par coût. La comparaison à un simple
  seuil sur l'entropie, qu'il faut battre pour justifier le RL, est codée mais pas encore lancée sur
  les vraies données. L'agent néglige les classes rares (67 % du gain en précision équilibrée).
- **Partie 2 : le RL n'a pas de résultat.** L'environnement et le script PPO fonctionnent (essai de
  512 pas), mais un entraînement utile demande ≈ 20 000 pas, soit ≈ 1 h 30 sur un portable. On ne
  peut donc pas dire que le RL améliore le contrôleur classique. Ce RL est volontairement restreint :
  il règle 6 paramètres de chaque saisie, il ne commande pas le bras.
- **Une simulation simplifiée.** Déchets rigides (films et sacs sont des boîtes et des ellipsoïdes,
  alors qu'ils se plient et s'emmêlent) ; un déchet à la fois, sans amas, alors que c'est la
  difficulté principale du tri robotisé ; convoyeur et ventouse modélisés plutôt que simulés
  finement, avec des coefficients d'étanchéité et des masses choisis par nous, pas mesurés ; une
  échelle supposée (une image de 256 px couvre ≈ 45 cm de tapis).
- **Une perception simulée.** Aucune image n'est traitée dans la boucle de la partie 2 : la
  position vient du simulateur, avec un bruit ajouté.
- **Un robot peu représentatif de l'industrie.** Un UR5e fait une saisie toutes les 3 à 4 s, un
  robot delta industriel 60 à 80 par minute. La conclusion « la cadence limite » dépend en partie de
  ce choix.
- **Des échantillons modestes, des réglages à la main.** 60 déchets par condition dans le benchmark
  de la partie 2 : un écart de 3 à 5 points n'y est pas significatif. Les paramètres du contrôleur
  ont été ajustés sur les mêmes scénarios que le benchmark, ce qui rend le résultat probablement un
  peu optimiste.

### Avec plus de temps

1. Relancer la partie 1 sur les données, puis la simulation de bout en bout avec les vraies
   matrices de confusion (`--confusion`).
2. Comparer PPO au seuil sur plusieurs graines, et pondérer la récompense par classe pour ne plus
   négliger les classes rares.
3. Entraîner le RL de la partie 2 et le comparer au contrôleur classique ; si le gain est nul, le dire.
4. Changer de problème : déchets en vrac et déformables, robot delta, RL qui choisit l'ordre de
   saisie pour gagner en cadence.

---

## 7. Organisation du dépôt

```
waste-sorting-ai/
├── README.md                     ce document
├── data/README.md                les données (non versionnées)
├── partie1/                      active sensing
│   ├── active_sensing_rl.py      classifieurs, environnement, PPO, références, exports
│   ├── results/                  résultats rapportés et sorties du script
│   └── tests/                    tests sur données synthétiques
├── partie2/                      simulateur MuJoCo (waste-picking-sim)
│   ├── src/wastesim/             scène, convoyeur, ventouse, perception, contrôleur, environnement RL
│   ├── scripts/                  fetch_assets, benchmark, record_demo, run_viewer, train_rl, build_catalog
│   ├── data/waste_catalog.csv    catalogue de déchets dérivé de SpectralWaste
│   ├── results/                  vidéo, gif, graphiques et CSV du benchmark
│   └── tests/
├── lien/                         bout en bout : simulation par stratégie, écarts appariés
│   └── results/
└── docs/
    ├── soutenance.pdf            slides de la soutenance (15 pages)
    ├── slides/                   source des slides et script qui produit le PDF
    ├── brand/                    identité « triage » : logo, symbole, bannière, et leur script
    └── figures/                  graphiques du README et des slides, et leur script
```

## 8. Équipe et méthode

**Équipe** : Arthur Seiller, Elena Rabadeux, Victoire Basse.

| Volet | Contenu |
|---|---|
| Partie 1 · active sensing | Classifieurs, environnement Gymnasium, agent PPO, expériences sur le coût du capteur |
| Partie 2 · physical AI | Simulateur MuJoCo, contrôleur d'interception, benchmark (code d'Elena Rabadeux) |
| Intégration | Dépôt, simulation de bout en bout, README, identité « triage », slides |

**L'identité « triage ».** Le nom réunit le tri et le triage, l'art de décider où dépenser une
ressource rare : c'est exactement ce que fait l'agent. Le symbole aligne les 27 bandes spectrales
gardées, dont un tiers seulement sont allumées, comme l'agent qui n'active le SWIR que sur 34 % des
objets ; le point du « i » est un carré infrarouge, le capteur qu'on n'allume qu'en cas de doute.
Le logotype est dessiné à partir des contours de la police Geist ; tout se régénère avec
[`docs/brand/make_brand.py`](docs/brand/make_brand.py) et [`docs/slides/build.py`](docs/slides/build.py).

**Utilisation d'outils d'IA.** Le code de la partie 2 a été écrit avec l'aide d'un assistant IA
(Claude) ; chaque comportement a été vérifié par des tests, des traces et des vidéos. L'intégration
(reprise du script de la partie 1, simulation de bout en bout, ce README, l'identité visuelle et les
slides) a aussi été faite avec Claude. Le script de la partie 1 réécrit redonne exactement les
sorties du script d'origine, vérifié sur des données synthétiques ; le premier commit du dépôt
garde le script d'origine.

## 9. Sources

- Casao et al., *SpectralWaste Dataset: Multimodal Data for Waste Sorting Automation*, IROS 2024 :
  [article](https://arxiv.org/abs/2403.18033), [données sur Zenodo](https://zenodo.org/records/10880544).
- Seuils de plastique recyclé du PPWR : [Projet Celsius](https://projetcelsius.com/en/blog/ppwr-recycled-plastic-content-targets/).
- Série B de Greyparrot : [Kurrant](https://kurrant.com/kurrantly-news/greyparrot-raises-27m-series-b-to-scale-ai-waste-sorting-platform/).
- Levée d'AMP Robotics : [TechCrunch](https://techcrunch.com/?p=2926592).
- Modèle du bras : [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), UR5e (licence BSD-3-Clause).
- Outils : [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org),
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io), [scikit-learn](https://scikit-learn.org).
- Police : [Geist et Geist Mono](https://github.com/vercel/geist-font) (SIL Open Font License).
