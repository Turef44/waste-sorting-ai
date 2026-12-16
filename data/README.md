# Données

Les données ne sont pas versionnées : la version réduite de SpectralWaste pèse 3 Go, et
`objects.csv` (1 Mo) en dérive. L'équipe les fournit sur demande. La partie 2 versionne un extrait
de `objects.csv` sans le spectre, suffisant pour la simulation : `partie2/data/waste_catalog.csv`
(classe, surface, boîte englobante, couleur moyenne, split).

| Fichier | Taille | Contenu | Utilisé par |
|---|---|---|---|
| `objects.csv` | 1 Mo | Une ligne par objet (2 930) : classe, scène, split, surface, boîte englobante, couleur moyenne, 27 bandes spectrales moyennes | Partie 1 (agent), partie 2 (tailles des déchets) |
| `spectralwaste_mini.zip` | 169 Mo | 50 scènes couvrant toutes les classes | Pour démarrer |
| `spectralwaste_reduit.zip` | 3,1 Go | Les 852 scènes : RGB, cube hyperspectral 27 bandes (`.npy`, uint16), masques | Entraînements sur images |

Pour lancer la partie 1, placez `objects.csv` ici, dans `data/objects.csv`
(ou donnez son chemin avec `--data`).

## D'où viennent ces fichiers

Données d'origine : SpectralWaste (Casao et al., *SpectralWaste Dataset: Multimodal Data for
Waste Sorting Automation*, IROS 2024), [Zenodo, enregistrement 10880544](https://zenodo.org/records/10880544).
852 scènes d'une usine de tri espagnole, filmées par une caméra RGB et une caméra hyperspectrale
Specim FX17 (224 bandes, 900 à 1 700 nm) recalées l'une sur l'autre, avec un masque par pixel.

Réduction faite par l'équipe (24 Go → 3 Go) : toutes les scènes et la résolution sont gardées ; on
retire 4 bandes bruitées à chaque bout du spectre, puis on moyenne les 216 restantes par paquets
de 8, ce qui donne 27 bandes. Contrôle rapide (gradient boosting sur des pixels isolés, 200 scènes
d'entraînement, 80 de test) : précision équilibrée de 0,53 avec 224 bandes, 0,52 avec 27 et 0,39
avec 3.

`objects.csv` compte 2 930 objets contre 2 059 dans l'article : un objet partiellement caché y est
compté en plusieurs morceaux, surtout les bandes vidéo.

## Colonnes lues par la partie 1

`class_name`, `split` (train / val / test), `scene`, `r_mean`, `r_std`, `g_mean`, `g_std`,
`b_mean`, `b_std`, `area_px`, `bbox_h`, `bbox_w`, `band00` à `band26`, `spec_std_mean`.
