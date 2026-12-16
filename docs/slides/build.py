"""Source de la soutenance « triage » : écrit les 15 slides et le PDF du dépôt.

Une seule source sert deux sorties :
- les fichiers du deck en ligne (slides/<id>.html, deck.css, deck.json), où les images pointent
  vers les fichiers importés dans le deck ;
- docs/soutenance.pdf, rendu par Chromium à partir des mêmes slides, avec les images locales.

    python docs/slides/build.py --font-dir chemin/vers/polices   # Geist[wght].ttf, GeistMono[wght].ttf
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[1]
sys.path.insert(0, str(RACINE / "docs" / "brand"))
import make_brand as marque  # noqa: E402

N_SLIDES = 15
EQUIPE = "Arthur Seiller · Elena Rabadeux · Victoire Basse"
DEPOT = "github.com/Turef44/waste-sorting-ai"

# image -> (adresse dans le deck en ligne, fichier local pour le PDF)
IMAGES = {
    "p1": ("/_blob/f51c92b17d69e3a8c189d7a8abaf4c40", RACINE / "docs/figures/p1_compromis.png"),
    "p2": ("/_blob/5855fe3a0a79c4f4075c38d98c9459fd", RACINE / "docs/figures/p2_benchmark.png"),
    "lien": ("/_blob/5bfe83dd23c4a1cae9532b0d8654b5f6", RACINE / "docs/figures/lien_bout_en_bout.png"),
    "demo": ("/_blob/c2deee46809fa67ba22780ab382a330d", RACINE / "docs/slides/media/demo_boucle.webp"),
}


# ------------------------------------------------------------------ dessins
def svg(contenu, w, h, label, cls=None):
    classe = f' class="{cls}"' if cls else ""
    return (f'<svg{classe} width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.2f} {h:.2f}" '
            f'aria-label="{label}">{contenu}</svg>')


def logo(police, hauteur, compact=False, mono=None):
    contenu, w, h = marque.lockup(police, hauteur, compact=compact,
                                  couleur=mono or marque.LIN, mono=mono)
    return svg(contenu, w, h, "triage")


def symbole_couverture():
    rects, w = marque.symbole(27, largeur=16, ecart=7, hauteur=440)
    return svg(rects, w, 440, "27 bandes spectrales de 900 à 1 700 nm, dont un tiers allumées")


def fleche(w=40, couleur=marque.BRUME, label="puis"):
    return svg(f'<path d="M2 12 H{w - 12}" stroke="{couleur}" stroke-width="3" stroke-linecap="round"/>'
               f'<path d="M{w - 14} 4 L{w - 2} 12 L{w - 14} 20 Z" fill="{couleur}"/>', w, 24, label, "fleche")


def icone_ok():
    return svg(f'<circle cx="16" cy="16" r="14" fill="none" stroke="{marque.LIN}" stroke-width="2.5"/>'
               f'<path d="M9 16.5 L14 21 L23 11" fill="none" stroke="{marque.LIN}" stroke-width="3" '
               f'stroke-linecap="round" stroke-linejoin="round"/>', 32, 32, "marche")


def icone_pas_encore():
    return svg(f'<circle cx="16" cy="16" r="14" fill="none" stroke="{marque.INFRAROUGE}" stroke-width="2.5"/>'
               f'<path d="M10 16 H22" stroke="{marque.INFRAROUGE}" stroke-width="3" stroke-linecap="round"/>',
               32, 32, "pas encore")


def icone_alerte():
    c = marque.INFRAROUGE
    return svg(f'<path d="M24 4 L45 42 H3 Z" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round"/>'
               f'<path d="M24 17 V29" stroke="{c}" stroke-width="3.5" stroke-linecap="round"/>'
               f'<circle cx="24" cy="35.5" r="2.3" fill="{c}"/>', 48, 48, "attention")


def fsm_fleches():
    """Flèches de la machine à états : boîtes de 336 × 120 aux abscisses 0, 442, 885, 1328."""
    trait, ir = marque.BRUME, marque.INFRAROUGE
    p = []

    def droite(x1, y, x2):
        sens = 1 if x2 > x1 else -1
        p.append(f'<path d="M{x1} {y} H{x2 - 13 * sens}" stroke="{trait}" stroke-width="3"/>')
        p.append(f'<path d="M{x2 - 14 * sens} {y - 8} L{x2} {y} L{x2 - 14 * sens} {y + 8} Z" fill="{trait}"/>')

    def verticale(x, y1, y2, couleur=trait):
        sens = 1 if y2 > y1 else -1
        p.append(f'<path d="M{x} {y1} V{y2 - 13 * sens}" stroke="{couleur}" stroke-width="3"/>')
        p.append(f'<path d="M{x - 8} {y2 - 14 * sens} L{x} {y2} L{x + 8} {y2 - 14 * sens} Z" fill="{couleur}"/>')

    droite(336, 60, 442)
    droite(778, 60, 885)
    droite(1221, 60, 1328)
    verticale(1496, 120, 260)
    droite(1328, 320, 1221)
    droite(885, 320, 778)
    droite(442, 320, 336)
    verticale(168, 260, 120)
    p.append(f'<path d="M1496 380 V430 H168 V393" fill="none" stroke="{ir}" stroke-width="3" stroke-dasharray="10 8"/>')
    p.append(f'<path d="M1053 380 V430" stroke="{ir}" stroke-width="3" stroke-dasharray="10 8"/>')
    p.append(f'<path d="M160 394 L168 380 L176 394 Z" fill="{ir}"/>')
    return (f'<svg style="position:absolute; left:0; top:0" width="1664" height="480" viewBox="0 0 1664 480" '
            f'aria-label="Huit états en boucle ; les échecs de levée et de transport renvoient au retour.">'
            + "".join(p) + "</svg>")


# ------------------------------------------------------------------ gabarits
def pied(police, gauche="X-HEC · Advanced AI · 2026"):
    return (f'<div class="foot"><div class="foot-gauche">{logo(police, 30, compact=True)}'
            f'<p>{gauche}</p></div><div class="foot-num"><p class="pg"></p><p>/ {N_SLIDES}</p></div></div>')


def tete(idx, titre, serre=False):
    return (f'<div class="head{" serre" if serre else ""}"><p class="idx">{idx}</p><h2>{titre}</h2></div>')


def img(cle, w, h, alt, ou):
    src = IMAGES[cle][0] if ou == "deck" else IMAGES[cle][1].as_uri()
    return f'<img src="{src}" alt="{alt}" style="width:{w}px; height:{h}px; object-fit:contain">'


def slides(police, ou):
    S = {}
    S["cover"] = f"""<section id="cover" class="plein cover" lang="fr" data-transition="fade">
<div class="cover-haut"><p class="label">X-HEC · Advanced AI · Soutenance du 17 décembre 2026</p><p class="label">Projet de groupe</p></div>
<div class="cover-grille">
<div class="cover-gauche">
{logo(police, 150)}
<p class="cover-accroche">Voir juste assez.<br>Trier juste.</p>
<p class="cover-sous">Un agent d’apprentissage par renforcement décide quand allumer la caméra hyperspectrale. Un bras robot simulé attrape ensuite le déchet en mouvement et le dépose dans le bon bac.</p>
</div>
<div class="cover-droite">
{symbole_couverture()}
<div class="cover-echelle"><p class="label">900 nm</p><p class="label">1 700 nm</p></div>
<p class="label">27 bandes SWIR · un tiers allumées</p>
</div>
</div>
<p class="cover-equipe">{EQUIPE}</p>
<aside>triage : « tri » et « triage », décider où dépenser une ressource rare. C’est exactement ce que fait l’agent avec la caméra hyperspectrale. Le symbole : les 27 bandes spectrales gardées, dont un tiers seulement sont allumées, comme l’agent qui n’active le SWIR que sur 34 % des objets.

Proposition de répartition : la personne qui a codé la partie 1 présente les slides 5 à 7, Elena les slides 8 à 10 (son simulateur), la troisième ouvre (1 à 4) et conclut (11 à 15). Durée visée : 12 à 15 minutes.

Accroche : « Dans un centre de tri, une caméra couleur voit la forme d’un déchet, pas sa matière. Une caméra hyperspectrale voit la matière, mais coûte cher. Notre projet pose deux questions : quand vaut-il la peine de l’allumer, et comment le robot attrape-t-il ensuite le déchet qui avance sur le tapis ? »</aside>
</section>"""

    S["probleme"] = f"""<section id="probleme" lang="fr">
{tete("01 — Le problème", "Trier mieux : une obligation, et un marché")}
<div class="g3">
<div class="stat entre"><p class="valeur">10–35&#160;%</p><p class="texte">de plastique recyclé imposé dans les emballages à partir de 2030 par le règlement européen PPWR.</p><p class="label">Projet Celsius</p></div>
<div class="stat entre e1"><p class="valeur">27&#160;M$</p><p class="texte">levés en juillet 2026 par Greyparrot, qui place des caméras IA au-dessus des tapis de tri.</p><p class="label">Kurrant</p></div>
<div class="stat entre e2"><p class="valeur">91&#160;M$</p><p class="texte">levés par AMP Robotics, qui ajoute des robots trieurs sur ces tapis.</p><p class="label">TechCrunch</p></div>
</div>
<div class="spectre">
<div class="spectre-noms"><p class="label" style="width:640px; color:#ECE7DD">RGB · forme et couleur</p><p class="label ir">SWIR · signature chimique de la matière, mais caméra coûteuse</p></div>
<div class="spectre-barre"><div class="bande-vis"></div><div class="bande-nir"></div><div class="bande-swir"></div></div>
<div class="spectre-graduations"><p class="label" style="position:absolute; left:0px; top:0px; width:200px">400 nm</p><p class="label" style="position:absolute; left:362px; top:0px; width:60px">700</p><p class="label" style="position:absolute; left:618px; top:0px; width:60px">900</p><p class="label" style="position:absolute; left:1464px; top:0px; width:200px; text-align:right">1 700 nm</p></div>
</div>
{pied(police, "Sources : Projet Celsius, Kurrant, TechCrunch")}
<aside>Message : le tri est un problème réel et urgent.

1. Réglementation : le règlement européen sur les emballages (PPWR) impose dès 2030 une part minimale de plastique recyclé, de 10 à 35 % selon la catégorie, et seul le plastique issu de déchets collectés compte. Il faut donc trier plus, et plus finement.
2. Marché : Greyparrot a levé 27 M$ en juillet 2026, AMP Robotics 91 M$.
3. La bande du bas : une caméra RGB voit de 400 à 700 nm, la forme et la couleur. Une caméra SWIR voit de 900 à 1 700 nm, la signature chimique de la matière, mais elle coûte bien plus cher. Le tri hyperspectral existe déjà en usine : notre apport, c’est la décision de quand l’utiliser, et le geste qui suit.</aside>
</section>"""

    S["idee"] = f"""<section id="idee" lang="fr">
{tete("02 — Notre approche", "Deux volets, reliés par la classe prédite")}
<div class="chaine">
<div class="noeud vis"><p class="noeud-num">01</p><p class="noeud-titre">Caméra RGB</p><p class="noeud-texte">toujours allumée</p></div>
{fleche()}
<div class="noeud"><p class="noeud-num">02</p><p class="noeud-titre">Agent triage</p><p class="noeud-texte">le RGB doute-t-il&#160;?</p></div>
{fleche()}
<div class="noeud ir"><p class="noeud-num">03</p><p class="noeud-titre">Caméra SWIR</p><p class="noeud-texte">seulement en cas de doute</p></div>
<div class="lien-cellule"><p class="label" style="color:#ECE7DD">classe prédite</p>{fleche(168, marque.LIN, "transmise au bras")}</div>
<div class="noeud"><p class="noeud-num">04</p><p class="noeud-titre">Bras UR5e</p><p class="noeud-texte">intercepte le déchet en mouvement</p></div>
{fleche()}
<div class="noeud"><p class="noeud-num">05</p><p class="noeud-titre">Bon bac</p><p class="noeud-texte">plastique, carton ou bourrage</p></div>
<div class="accolade a1"><p class="label ir">Partie 1 · active sensing</p><p class="texte">Décider ce qu’est le déchet</p></div>
<div class="accolade a2"><p class="label ir">Partie 2 · physical AI</p><p class="texte">Décider comment l’attraper</p></div>
</div>
<div class="approche-texte">
<p class="lead">Une erreur de la partie 1 devient, dans la partie 2, un déchet bien attrapé mais déposé dans le mauvais bac. C’est ce qui relie les deux volets, et ce que nous mesurons de bout en bout.</p>
<p class="lead muted">Le tri hyperspectral existe déjà en usine. Notre apport n’est pas le capteur : c’est la décision de quand l’utiliser, puis le geste qui suit.</p>
</div>
{pied(police)}
<aside>Lire la chaîne de gauche à droite. 1 : la caméra RGB regarde chaque déchet, c’est rapide et peu coûteux. 2 : l’agent lit la sortie du classifieur RGB et juge s’il y a doute. 3 : seulement dans ce cas, il allume la caméra SWIR. 4 : la classe prédite part au bras robot, qui intercepte le déchet sur le tapis. 5 : le bras le dépose dans le bac de sa classe : plastique (film, panier, sac), carton, ou « bourrage » (bandes vidéo et filaments, qui bloquent les machines).

Point clé : une seule information relie les deux parties, la classe prédite.</aside>
</section>"""

    barres = [("Bande vidéo", 1153), ("Sac poubelle", 869), ("Film", 346), ("Panier", 340), ("Filament", 158), ("Carton", 64)]
    lignes_barres = "".join(
        f'<div class="barre-ligne"><p class="barre-nom">{n}</p><div class="barre" style="width:{round(v / 1153 * 480)}px"></div>'
        f'<p class="barre-val">{v:,}</p></div>'.replace(",", "&#160;") for n, v in barres)
    S["donnees"] = f"""<section id="donnees" lang="fr">
{tete("03 — Les données", "SpectralWaste : une vraie usine de tri")}
<div class="donnees">
<div class="faits">
<div class="fait"><p class="label ir">852 scènes annotées</p><p class="texte">filmées dans une usine de tri espagnole : 514 d’entraînement, 167 de validation, 171 de test.</p></div>
<div class="fait"><p class="label ir">RGB + hyperspectral</p><p class="texte">une image RGB et un cube de 224 bandes (900 à 1 700 nm) recalés, plus un masque par pixel.</p></div>
<div class="fait"><p class="label ir">2 930 objets</p><p class="texte">résumés dans objects.csv (classe, taille, couleur, spectre moyens) : l’entrée des deux parties.</p></div>
</div>
<div class="barres"><p class="label" style="margin-bottom:8px">Objets par classe : très déséquilibré</p>{lignes_barres}</div>
</div>
<div class="bandeau">
<div><p class="carte-titre">24 Go → 3 Go</p><p class="label">224 bandes moyennées par 8 → 27. Précision équilibrée d’un classifieur de pixels :</p></div>
<div class="stat"><p class="valeur moyenne">0,53</p><p class="label">224 bandes</p></div>
<div class="stat"><p class="valeur moyenne ir">0,52</p><p class="label">27 bandes, gardées</p></div>
<div class="stat"><p class="valeur moyenne brume">0,39</p><p class="label">3 bandes</p></div>
</div>
{pied(police, "Casao et al., SpectralWaste, IROS 2024")}
<aside>SpectralWaste (Casao et al., IROS 2024) : une caméra RGB et une caméra hyperspectrale Specim FX17 synchronisées au-dessus du tapis d’une vraie usine. 6 classes : les objets qui bloquent les machines (films, filaments, sacs) ou qui ont de la valeur (carton). Les classes sont très déséquilibrées : c’est pour ça que nous regardons aussi la précision équilibrée.

Allègement de 24 Go à 3 Go : toutes les scènes et la résolution sont gardées, seul le spectre est compressé (4 bandes bruitées retirées à chaque bout, puis moyenne par paquets de 8). Contrôle : 0,53 avec 224 bandes, 0,52 avec 27, 0,39 avec 3. La réduction ne coûte presque rien, et la chute à 3 bandes montre l’intérêt de l’hyperspectral. Limite : test rapide, sur des pixels isolés.</aside>
</section>"""

    S["p1-agent"] = f"""<section id="p1-agent" lang="fr">
{tete("04 — Partie 1 · active sensing", "L’agent choisit son capteur, objet par objet")}
<div class="trio">
<div class="carte entre"><p class="label ir">01 · Il observe</p><ul class="liste petite"><li>l’incertitude (entropie) du classifieur RGB</li><li>sa probabilité la plus haute</li><li>la taille de l’objet</li><li>la classe prédite par le RGB</li></ul></div>
{fleche(48)}
<div class="carte ir entre e1"><p class="label ir">02 · Il décide</p><p class="carte-titre">0 · garder le RGB</p><p class="carte-titre ir">1 · allumer le SWIR</p><p class="label">et prendre la classe du classifieur RGB + spectre</p></div>
{fleche(48)}
<div class="carte entre e2"><p class="label ir">03 · Il reçoit</p><p class="carte-titre">+1 si juste, −1 sinon</p><p class="carte-titre ir">− c si SWIR allumé</p><p class="label">un épisode = un objet ; c fixe le prix du capteur</p></div>
</div>
<div class="g2 notes">
<div class="note"><p class="note-titre">Deux forêts aléatoires, 200 arbres</p><p class="texte muted">RGB : couleur, surface, boîte englobante (9 variables). RGB + spectre : les mêmes, plus 27 bandes et la dispersion spectrale (37).</p></div>
<div class="note"><p class="note-titre">Entraîné sans tricher</p><p class="texte muted">PPO, 60 000 objets. Probabilités hors échantillon, validation croisée groupée par scène ; les 580 objets de test restent à part.</p></div>
</div>
{pied(police, "partie1/active_sensing_rl.py")}
<aside>Le problème posé à l’agent, en trois temps.

1. Il observe quatre nombres tirés de la sortie du classifieur RGB : l’entropie normalisée (0 = sûr, 1 = au hasard), la probabilité maximale, la taille de l’objet et la classe prédite.
2. Il décide : garder la classe RGB, ou allumer la caméra SWIR et prendre la classe du second classifieur (RGB + 27 bandes).
3. Il reçoit +1 si la classe finale est juste, −1 sinon, moins le coût c s’il a allumé le SWIR. Un épisode dure un objet.

Pourquoi les prédictions hors échantillon : sur des objets que la forêt a déjà vus, ses probabilités seraient trop confiantes, et l’agent apprendrait qu’il n’a jamais besoin du SWIR. La validation croisée est groupée par scène pour qu’aucune scène ne serve à la fois à l’entraînement et à la validation.</aside>
</section>"""

    S["p1-resultats"] = f"""<section id="p1-resultats" lang="fr">
{tete("04 — Partie 1 · résultats sur le test", "À coût 0,1 : le SWIR sur 34 % des objets, 86 % du gain")}
{img("p1", 1664, 540, "Deux graphiques : précision et précision équilibrée selon la part des objets envoyés au SWIR. Toujours RGB : 0,733 et 0,610. Toujours SWIR : 0,833 et 0,793. Agent : 0,802 et 0,694 à 21 % (coût 0,2), 0,819 et 0,732 à 34 % (coût 0,1), 0,814 et 0,739 à 67 % (coût 0,05). Les points de l’agent sont au-dessus de la droite qui relie les deux stratégies fixes.", ou)}
{pied(police, "580 objets de test · PPO, 60 000 pas, une seule graine")}
<aside>Comment lire : en abscisse, la part des objets pour lesquels on allume le SWIR ; en ordonnée, la précision (à gauche) et la précision équilibrée (à droite).

Les deux points gris sont les stratégies fixes : toujours RGB (0,733) et toujours SWIR (0,833). La droite pointillée, c’est ce qu’on obtiendrait en allumant le SWIR au hasard sur la même part d’objets.

L’agent (en orange) est au-dessus de cette droite : il choisit mieux que le hasard. À coût 0,1, il n’allume le SWIR que sur 34 % des objets et atteint 0,819, soit 86 % du gain entre RGB seul et SWIR permanent. En macro-F1 : 0,748 contre 0,756, 95 % du gain.</aside>
</section>"""

    S["p1-lecture"] = f"""<section id="p1-lecture" lang="fr">
{tete("04 — Partie 1 · lecture", "Ce que l’agent a appris")}
<div class="g3">
<div class="carte entre"><p class="carte-titre">Il allume le SWIR quand le RGB doute</p><div class="duo"><div class="stat"><p class="valeur moyenne ir">0,66</p><p class="label">entropie RGB quand il allume le SWIR</p></div><div class="stat"><p class="valeur moyenne">0,36</p><p class="label">quand il garde le RGB</p></div></div></div>
<div class="carte entre e1"><p class="carte-titre">Le coût règle le compromis</p>
<table class="tbl"><tr><th>coût</th><th class="num">SWIR</th><th class="num">précision</th></tr><tr><td>0,2</td><td class="num">21&#160;%</td><td class="num">0,802</td></tr><tr class="hl"><td>0,1</td><td class="num">34&#160;%</td><td class="num">0,819</td></tr><tr><td>0,05</td><td class="num">67&#160;%</td><td class="num">0,814</td></tr></table></div>
<div class="carte entre e2"><p class="carte-titre">Il néglige les classes rares</p><div class="duo"><div class="stat"><p class="valeur moyenne">86&#160;%</p><p class="label">du gain en précision</p></div><div class="stat"><p class="valeur moyenne brume">67&#160;%</p><p class="label">en précision équilibrée</p></div></div></div>
</div>
<div class="alerte">{icone_alerte()}<p><b>À vérifier.</b> Une seule graine : à coût 0,05, deux fois plus de SWIR qu’à 0,1, sans gain. Et un épisode ne dure qu’un pas (un bandit contextuel) : il faut comparer PPO à un simple seuil sur l’entropie, que le script calcule désormais.</p></div>
{pied(police, "580 objets de test · entropie normalisée : 0 = sûr, 1 = au hasard")}
<aside>Trois lectures, puis ce qu’il faut vérifier.

1. L’agent a appris le comportement attendu : il allume le SWIR sur les objets où le RGB est incertain (entropie 0,66 contre 0,36, à coût 0,1).
2. Le coût a un sens concret : avec +1 / −1, allumer le SWIR vaut la peine s’il augmente la probabilité d’avoir juste d’au moins c / 2. À coût 0,1, il faut gagner 5 points.
3. La récompense compte chaque objet pareil : l’agent optimise la précision globale et récupère 86 % du gain, mais seulement 67 % en précision équilibrée. Les classes rares (64 cartons) pèsent peu. Une récompense pondérée par classe corrigerait ça.

À dire honnêtement : une seule graine par coût, et un problème à un pas, donc un bandit contextuel. La référence naturelle est un seuil sur l’entropie. Si PPO ne fait pas mieux, l’intérêt du travail est la formulation (le coût du capteur dans la récompense), pas l’algorithme.</aside>
</section>"""

    S["p2-simulation"] = f"""<section id="p2-simulation" lang="fr">
{tete("05 — Partie 2 · physical AI", "Un bras UR5e trie des déchets en mouvement")}
<div class="p2">
<div class="media">{img("demo", 960, 540, "Simulation MuJoCo : le bras UR5e saisit un sac poubelle sur le tapis roulant avec sa ventouse et l’emporte vers les bacs rouge, bleu et jaune. En haut à gauche, l’état du contrôleur.", ou)}<p class="label">Simulation MuJoCo · tapis à 0,25 m/s · état du contrôleur en haut à gauche</p></div>
<div class="faits-p2">
<div class="fait-p2"><p class="note-titre">Des déchets réalistes</p><p class="texte muted">Chacun reprend la taille, la forme et la couleur d’un des 2 930 objets réels.</p></div>
<div class="fait-p2"><p class="note-titre">Une ventouse qui peut lâcher</p><p class="texte muted">Elle tient tant que l’effort reste sous 50 N × qualité d’étanchéité.</p></div>
<div class="fait-p2"><p class="note-titre">Une perception imparfaite</p><p class="texte muted">Position bruitée et en retard, vitesse estimée, classe parfois fausse.</p></div>
</div>
</div>
{pied(police, "MuJoCo · UR5e de MuJoCo Menagerie (BSD-3) · partie2/")}
<aside>[Elena] La vidéo tourne en boucle sur la slide ; la version complète est dans partie2/results/demo.mp4 (6 déchets sur 6 triés).

La scène : un bras UR5e muni d’une ventouse, un tapis de 2,6 m, trois bacs. Choix faits : MuJoCo plutôt que PyBullet ou Isaac Sim (standard de la recherche, gratuit, tourne sur un portable) ; une ventouse plutôt qu’une pince, comme les robots de tri réels ; le UR5e existe prêt à l’emploi dans MuJoCo Menagerie.

Ce qui rend la simulation crédible : les déchets reprennent les dimensions des objets réels de SpectralWaste ; la ventouse décroche si l’effort dépasse 50 N × qualité d’étanchéité (film 0,9, sac 0,65, carton 0,55 ; un filament de 8 mm couvre mal une ventouse de 50 mm) ; la perception a du bruit et de la latence réglables. MuJoCo n’a pas de tapis roulant : une force de traction, bornée par le frottement, entraîne les déchets.</aside>
</section>"""

    noeuds = [("01", "Attente", "choisit un déchet atteignable", 0, 0, ""),
              ("02", "Approche", "vise le point de rendez-vous", 442, 0, ""),
              ("03", "Suivi", "roule avec le tapis jusqu’à 1,2 cm", 885, 0, " ir"),
              ("04", "Descente", "ventouse activée, suit toujours", 1328, 0, ""),
              ("05", "Levée", "le déchet est-il tenu&#160;?", 1328, 260, ""),
              ("06", "Transport", "vers le bon bac, plus lent si lourd", 885, 260, ""),
              ("07", "Lâcher", "bras immobile au-dessus du bac", 442, 260, ""),
              ("08", "Retour", "vers l’attente", 0, 260, "")]
    boites = "".join(f'<div class="noeud{c}" style="left:{x}px; top:{y}px"><p class="noeud-titre"><span class="ir">{n}</span> {t}</p>'
                     f'<p class="noeud-texte">{d}</p></div>' for n, t, d, x, y, c in noeuds)
    S["p2-controleur"] = f"""<section id="p2-controleur" lang="fr">
{tete("05 — Partie 2 · le contrôleur", "Se caler sur le déchet avant de descendre", serre=True)}
<div class="fsm">
{fsm_fleches()}
{boites}
<p class="label" style="position:absolute; left:1512px; top:172px; width:140px">contact</p>
<p class="label ir" style="position:absolute; left:520px; top:442px; width:560px">échec : prise ratée ou déchet tombé</p>
</div>
<div class="g2 notes" style="margin-top:28px">
<div class="note"><p class="note-titre">Anticiper le retard des moteurs</p><p class="texte muted">0,2 s de retard sur une rampe, soit 5 cm à 0,25 m/s : on ajoute la vitesse du déchet à la consigne.</p></div>
<div class="note"><p class="note-titre">Corriger et contourner</p><p class="texte muted">Correction intégrale contre la gravité ; trajets vers les bacs dans l’espace des articulations.</p></div>
</div>
{pied(police, "partie2/src/wastesim/controller.py")}
<aside>[Elena] Le contrôleur classique est une machine à 8 états, écrite avant tout RL pour garantir une démo qui marche et avoir une référence chiffrée.

L’étape décisive est le suivi (en orange) : le bras prédit où sera le déchet quand il arrivera, se met au-dessus, roule avec le tapis, et ne descend qu’une fois calé à moins de 1,2 cm. Il continue de suivre pendant la descente.

Deux corrections ont été indispensables : une anticipation en vitesse (sans elle, 0,2 s de retard = 5 cm d’écart à 0,25 m/s) et une correction intégrale contre la gravité. Les échecs, en pointillés, renvoient toujours le bras en position d’attente.</aside>
</section>"""

    S["p2-resultats"] = f"""<section id="p2-resultats" lang="fr">
{tete("05 — Partie 2 · résultats du contrôleur", "La cadence limite, pas la précision", serre=True)}
<p class="lead muted" style="margin-bottom:28px">Un cycle complet dure ≈ 3,7 s : si les déchets arrivent plus vite, le bras en laisse passer.</p>
{img("p2", 1664, 560, "Cinq petits graphiques de la part des déchets triés dans le bon bac. Vitesse du tapis : 90 % à 0,15 m/s, 85 %, 75 %, 73 % à 0,5 m/s. Cadence : 63 % avec un déchet toutes les 2,5 s, 72 %, 85 %, 97 % toutes les 5 s, avec un trait à 3,7 s, la durée d’un cycle. Bruit de position : 85 %, 83 %, 82 %, 67 % à 2 cm. Latence non compensée, tapis à 0,5 m/s : 73 % jusqu’à 0,1 s, 48 % à 0,2 s. Erreur de classe : trié 85 %, 80 %, 72 %, 60 % de 0 à 30 % d’erreurs, alors que la part saisie reste vers 85 %.", ou)}
{pied(police, "60 déchets par condition : un écart de 3 à 5 points n’est pas significatif")}
<aside>[Elena] Cinq expériences, un paramètre à la fois autour de la référence : tapis à 0,25 m/s, un déchet toutes les 4 s, perception parfaite.

Cadence : le vrai facteur limitant, 97 % avec un déchet toutes les 5 s, 63 % toutes les 2,5 s. Vitesse du tapis : 90 % à 0,15 m/s, 73 % à 0,5 m/s (le déchet ne reste que 1,7 s dans la zone atteignable). Bruit : sans effet jusqu’à 1 cm, 67 % à 2 cm. Latence non compensée : rien jusqu’à 0,1 s, puis 48 % à 0,2 s ; dater les images à la prise de vue supprime l’effet. Erreur de classe : le bras saisit toujours, mais le tri correct tombe de 85 % à 60 % : c’est le pont vers la partie 1.</aside>
</section>"""

    S["lien"] = f"""<section id="lien" lang="fr">
{tete("06 — Le lien entre les deux parties", "Une erreur de classe finit dans le mauvais bac")}
<div class="lien">
{img("lien", 900, 576, "Part des déchets déposés dans le bon bac, simulée sur 600 déchets par stratégie : classe toujours juste 82,5 %, toujours RGB 67,0 %, agent à coût 0,2 70,8 %, à coût 0,1 71,5 %, à coût 0,05 71,3 %, toujours SWIR 72,5 %, avec des intervalles à 95 % d’environ plus ou moins 3,5 points.", ou)}
<div class="lien-droite">
<div class="stat"><p class="valeur ir">+4,5 pts</p><p class="texte">de déchets dans le bon bac avec l’agent qu’avec le RGB seul (IC 95 % : +2,7 à +6,5).</p></div>
<div class="stat"><p class="valeur moyenne brume">+1,0 pt</p><p class="texte muted">seulement, en allumant le SWIR partout : trois fois plus d’usage du capteur.</p></div>
<p class="label">Simulé avec le taux d’erreur de chaque stratégie, erreurs tirées au hasard ; la vraie matrice de confusion reste à brancher.</p>
</div>
</div>
{pied(police, "lien/bout_en_bout.py · mêmes 600 déchets pour chaque stratégie")}
<aside>C’est le résultat qui relie les deux volets, et il est simulé, pas estimé.

Méthode : on fait tourner le simulateur de la partie 2 avec, pour chaque déchet, la classe que donnerait chaque stratégie de la partie 1. Chaque stratégie se trompe avec son taux d’erreur mesuré sur le test (26,7 % pour le RGB, 18,1 % pour l’agent à coût 0,1, 16,7 % pour le SWIR). Les 600 déchets suivent la répartition des classes du test, et ce sont les mêmes pour toutes les stratégies : seule la classe donnée au robot change.

Résultat : 67,0 % dans le bon bac en RGB seul, 71,5 % avec l’agent, 72,5 % avec le SWIR partout. Écarts appariés : +4,5 points pour l’agent (IC 95 % : +2,7 à +6,5), puis seulement +1,0 point pour le SWIR partout. Même avec une classe toujours juste, on plafonne à 82,5 % : le reste, ce sont des déchets que le bras n’a pas eu le temps d’attraper.

Limite à dire : les erreurs sont tirées au hasard. Or 30 % des erreurs du RGB tombent déjà dans le bon bac (un film pris pour un sac reste du plastique). Le script sait lire les vraies matrices de confusion ; il reste à relancer la partie 1 sur les données pour les obtenir.</aside>
</section>"""

    items_ok = ["L’agent n’allume le SWIR que sur 34 % des objets et garde 86 % du gain de précision.",
                "Son comportement s’explique : il allume le SWIR quand le RGB doute.",
                "Le bras trie 97 % des déchets quand il a le temps, sur un tapis jusqu’à 0,5 m/s.",
                "De bout en bout, l’agent ajoute 4,5 points de déchets dans le bon bac (simulé)."]
    items_ko = ["Les vraies matrices de confusion ne sont pas encore simulées : erreurs tirées au hasard.",
                "PPO n’est pas encore comparé à un seuil simple, ni sur plusieurs graines.",
                "Le RL de la partie 2 tourne, mais n’a pas été entraîné assez longtemps pour conclure.",
                "Avec moins de 4 s entre deux déchets ou 2 cm de bruit, le tri se dégrade nettement."]
    col_ok = "".join(f'<div class="item">{icone_ok()}<p>{x}</p></div>' for x in items_ok)
    col_ko = "".join(f'<div class="item">{icone_pas_encore()}<p>{x}</p></div>' for x in items_ko)
    S["bilan"] = f"""<section id="bilan" lang="fr">
{tete("07 — Bilan", "Ce qui marche, et ce qui ne marche pas encore")}
<div class="verdict">
<div class="colonne"><p class="label" style="color:#ECE7DD">Ce qui marche</p>{col_ok}</div>
<div class="colonne ko"><p class="label ir">Pas encore</p>{col_ko}</div>
</div>
{pied(police)}
<aside>Le bilan, tel qu’il est écrit dans le README.

Ce qui marche : l’agent fait le compromis attendu, son comportement s’explique, le contrôleur trie presque tout quand il a le temps, et la chaîne complète tourne : en simulation, l’agent ajoute 4,5 points de déchets dans le bon bac par rapport au RGB seul.

Ce qui ne marche pas encore : la simulation de bout en bout utilise des erreurs tirées au hasard, pas encore la vraie matrice de confusion ; PPO n’a pas été comparé à une règle de seuil ni répété sur plusieurs graines ; le RL de la partie 2 n’a été testé que sur 512 pas ; et le contrôleur se dégrade dès que la cadence ou le bruit augmentent.</aside>
</section>"""

    S["limites"] = f"""<section id="limites" lang="fr">
{tete("07 — Regard critique", "Les limites, dites franchement")}
<div class="g3">
<div class="carte"><p class="carte-titre">La simulation</p><ul class="liste petite"><li>Déchets rigides : en vrai, films et sacs se plient et s’emmêlent.</li><li>Un déchet à la fois : pas d’amas, la vraie difficulté du tri robotisé.</li><li>Étanchéité et masses choisies par nous, pas mesurées.</li><li>Un UR5e fait une saisie toutes les 3 à 4 s ; un robot delta, 60 à 80 par minute.</li></ul></div>
<div class="carte"><p class="carte-titre">L’évaluation</p><ul class="liste petite"><li>Partie 2 : 60 déchets par condition, écarts de 3 à 5 points non significatifs.</li><li>Contrôleur réglé sur les scénarios du benchmark : un peu optimiste.</li><li>Partie 1 : une seule graine, 580 objets de test.</li><li>Échelle supposée : une image de 256 px ≈ 45 cm de tapis.</li></ul></div>
<div class="carte"><p class="carte-titre">La perception et le RL</p><ul class="liste petite"><li>Partie 2 : aucune image traitée dans la boucle.</li><li>Partie 1 : des moyennes par objet, sans segmentation.</li><li>Bout en bout : erreurs tirées au hasard, pas la vraie matrice.</li><li>Le RL de la partie 2 règle 6 paramètres de la saisie : il ne commande pas le bras.</li></ul></div>
</div>
<div class="ia"><p class="label">Code écrit avec l’aide d’un assistant IA (Claude) ; chaque brique vérifiée par des tests, des traces et des vidéos.</p></div>
{pied(police)}
<aside>Les limites à assumer devant le jury. Le résultat principal (97 % dans de bonnes conditions) vaut pour une simulation simplifiée, pas pour une ligne de tri réelle.

Simulation : déchets rigides, pas d’amas, convoyeur et ventouse modélisés plutôt que simulés finement, robot collaboratif lent ; la conclusion « la cadence limite » dépend en partie de ce choix de robot. Évaluation : petits échantillons, réglages faits à la main, une seule graine pour l’agent. Perception et RL : pas d’image dans la boucle, des moyennes par objet, des erreurs de classe tirées au hasard dans la simulation de bout en bout, et un RL de partie 2 volontairement restreint.

Sur la méthode : dire que le code a été écrit avec un assistant IA, et pouvoir expliquer chaque brique.</aside>
</section>"""

    suites = [("01", "Brancher les vraies matrices de confusion", "Le script de bout en bout les lit déjà : il reste à relancer la partie 1 sur les données."),
              ("02", "Tester PPO contre un simple seuil", "Sur plusieurs graines, avec une récompense pondérée par classe."),
              ("03", "Entraîner le RL de la partie 2", "20 000 pas (≈ 1 h 30) face au contrôleur classique. Si le gain est nul, le dire."),
              ("04", "Des déchets en vrac et souples", "Amas, chevauchements, films qui se plient : la vraie difficulté d’une ligne de tri."),
              ("05", "Un robot delta", "60 à 80 saisies par minute : la cadence resterait-elle la limite ?"),
              ("06", "Choisir l’ordre de saisie", "Laisser l’agent décider quel déchet prendre, pour gagner en cadence.")]
    cartes = "".join(f'<div class="carte"><p class="suite-num">{n}</p><p class="carte-titre">{t}</p><p class="desc">{d}</p></div>'
                     for n, t, d in suites)
    S["suite"] = f"""<section id="suite" class="suite" lang="fr">
{tete("08 — Avec plus de temps", "Ce que nous ferions ensuite")}
<div class="g3" style="row-gap:32px">{cartes}</div>
{pied(police)}
<aside>Dans l’ordre de priorité. 1 à 3 sont à portée de main : le code est prêt, il manque des données ou du temps de calcul. La première est la plus importante : elle remplace les erreurs tirées au hasard par les vraies confusions de la partie 1.

4 à 6 changent le problème : un flux en vrac avec des objets déformables (MuJoCo sait les simuler, plus lentement), un robot industriel plus rapide, et un RL qui choisit l’ordre de saisie plutôt que de régler une saisie.</aside>
</section>"""

    S["fin"] = f"""<section id="fin" class="plein infrarouge fin" lang="fr">
<div><p class="label">Merci</p><p class="fin-titre" style="margin-top:24px">Des questions ?</p>
<div class="recap">
<p><b>Partie 1.</b> L’agent allume le SWIR sur 34 % des objets et garde 86 % du gain de précision.</p>
<p><b>Partie 2.</b> Le bras trie 97 % des déchets quand il a le temps ; la cadence est la limite.</p>
<p><b>Ensemble.</b> +4,5 points de déchets dans le bon bac grâce à l’agent, en simulation.</p>
</div></div>
<div class="fin-bas"><div>{logo(police, 72, mono=marque.NUIT)}</div><div style="display:flex; flex-direction:column; align-items:flex-end; gap:6px"><p>{DEPOT}</p><p>{EQUIPE}</p></div></div>
<aside>Conclure en une phrase : « Voir juste assez, trier juste : notre agent garde l’essentiel du gain de l’hyperspectral en ne l’allumant que sur un tiers des déchets, et le simulateur montre ce que ce gain devient dans le bac : +4,5 points de tri correct. »

Questions probables :
- Pourquoi PPO pour un épisode d’un pas ? C’est un bandit contextuel ; PPO marche, mais un seuil sur l’entropie est la bonne référence, et c’est la prochaine comparaison (le script la calcule).
- Pourquoi des forêts aléatoires ? Peu de données (2 930 objets, 64 cartons) et des variables moyennes par objet : une forêt est robuste et rapide.
- Le 97 % est-il réaliste ? En simulation simplifiée seulement : un déchet à la fois, rigide, sur un robot collaboratif lent.
- Le +4,5 points est-il solide ? Il est apparié (mêmes 600 déchets), donc l’intervalle est serré (+2,7 à +6,5), mais les erreurs sont tirées au hasard : la vraie matrice de confusion reste à brancher.
- Qu’a fait l’IA ? Le code a été écrit avec un assistant (Claude) ; chaque brique a été vérifiée, et nous savons l’expliquer.</aside>
</section>"""
    return S


ORDRE = ["cover", "probleme", "idee", "donnees", "p1-agent", "p1-resultats", "p1-lecture",
         "p2-simulation", "p2-controleur", "p2-resultats", "lien", "bilan", "limites", "suite", "fin"]


def ecrire_deck(police, dossier_deck):
    S = slides(police, "deck")
    (dossier_deck / "slides").mkdir(parents=True, exist_ok=True)
    for i in ORDRE:
        (dossier_deck / "slides" / f"{i}.html").write_text(S[i] + "\n", encoding="utf8")
    if (dossier_deck / "deck.css").resolve() != (ICI / "deck.css").resolve():
        shutil.copy(ICI / "deck.css", dossier_deck / "deck.css")
    return S


def ecrire_pdf(police, dossier_polices, sortie_pdf, apercus=None):
    S = slides(police, "pdf")
    css = (ICI / "deck.css").read_text(encoding="utf8")
    polices = (f"@font-face {{ font-family: 'Geist'; src: url('{(dossier_polices / 'Geist[wght].ttf').as_uri()}'); font-weight: 100 900; }}\n"
               f"@font-face {{ font-family: 'Geist Mono'; src: url('{(dossier_polices / 'GeistMono[wght].ttf').as_uri()}'); font-weight: 100 900; }}\n")
    impression = ("@page { size: 1920px 1080px; margin: 0; }\n"
                  "html, body { margin: 0; padding: 0; background: #0B0E13; }\n"
                  "section { width: 1920px; height: 1080px; position: relative; overflow: hidden; break-after: page; }\n"
                  "section aside { display: none; }\n"
                  ".entre { animation: none; }\n")
    corps = "\n".join(re.sub(r"<aside>.*?</aside>", "", S[i], flags=re.S) for i in ORDRE)
    html = f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><style>{polices}{css}{impression}</style></head><body>{corps}</body></html>"
    page = sortie_pdf.with_suffix(".html")
    page.write_text(html, encoding="utf8")
    cmd = ["node", str(ICI / "render_pdf.cjs"), str(page), str(sortie_pdf)] + ([str(apercus)] if apercus else [])
    subprocess.run(cmd, check=True)
    page.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", type=Path, required=True)
    ap.add_argument("--deck", type=Path, default=ICI, help="dossier où écrire slides/ et deck.css")
    ap.add_argument("--pdf", type=Path, default=RACINE / "docs" / "soutenance.pdf")
    ap.add_argument("--apercus", type=Path, default=None, help="dossier de captures PNG (facultatif)")
    a = ap.parse_args()
    police = str(a.font_dir / "Geist[wght].ttf")
    ecrire_deck(police, a.deck)
    ecrire_pdf(police, a.font_dir, a.pdf, a.apercus)
    print("deck :", a.deck, "| pdf :", a.pdf)


if __name__ == "__main__":
    main()
