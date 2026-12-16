"""Identité « triage » : logotype vectoriel, symbole spectral et bannière du README.

Le logotype est dessiné à partir des contours de la police Geist (SIL OFL) graissée à 600 : le point
du « i » est remplacé par un carré infrarouge, le capteur qu'on n'allume qu'en cas de doute. Le
symbole aligne les 27 bandes spectrales gardées (900 à 1 700 nm) ; un tiers seulement sont allumées,
comme l'agent qui n'active le SWIR que sur 34 % des objets.

    python docs/brand/make_brand.py --font chemin/vers/Geist[wght].ttf --out docs/brand
"""
import argparse
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

NUIT, ARDOISE, TRAIT, BRUME, LIN = "#0B0E13", "#141922", "#262D38", "#8E98A6", "#ECE7DD"
INFRAROUGE = "#FF5B37"
# rampe « magma » : du violet (900 nm) à l'or (1 700 nm)
RAMPE = ["#5B1A8E", "#A3307E", "#E04F62", "#FB8A43", "#FCD25E"]
ETEINT = "#2A303B"
ALLUMEES_27 = {1, 4, 5, 9, 12, 16, 18, 21, 25}   # 9 bandes sur 27, soit un tiers
ALLUMEES_9 = {1, 5, 7}                            # version compacte : 3 barres sur 9


def couleur_rampe(t):
    t = min(max(t, 0.0), 1.0) * (len(RAMPE) - 1)
    i = min(int(t), len(RAMPE) - 2)
    f = t - i
    a = [int(RAMPE[i][k:k + 2], 16) for k in (1, 3, 5)]
    b = [int(RAMPE[i + 1][k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02X}" for x, y in zip(a, b))


def symbole(n=27, largeur=6.0, ecart=3.0, hauteur=96.0, allumees=ALLUMEES_27, eteint=ETEINT,
            mono=None, x0=0.0, y0=0.0):
    """Barres verticales ; renvoie (éléments SVG, largeur totale)."""
    rects = []
    for i in range(n):
        x = x0 + i * (largeur + ecart)
        if mono:
            fill, op = mono, (1.0 if i in allumees else 0.28)
        else:
            fill, op = (couleur_rampe(i / (n - 1)), 1.0) if i in allumees else (eteint, 1.0)
        rects.append(f'<rect x="{x:.2f}" y="{y0:.2f}" width="{largeur:.2f}" height="{hauteur:.2f}" '
                     f'rx="{min(largeur / 2, 2):.2f}" fill="{fill}" opacity="{op}"/>')
    return "".join(rects), n * largeur + (n - 1) * ecart


def logotype(font_path, graisse=600, approche=-18):
    """Contours de « triage » (avec un ı sans point) et position du carré du point."""
    font = TTFont(font_path)
    font = instantiateVariableFont(font, {"wght": graisse})
    gs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    asc = font["hhea"].ascent
    xh = font["OS/2"].sxHeight
    chemins, x, point = [], 0, None
    for ch in "trıage":
        nom = cmap[ord(ch)]
        pen = SVGPathPen(gs)
        gs[nom].draw(TransformPen(pen, (1, 0, 0, -1, x, asc)))
        chemins.append(pen.getCommands())
        if ch == "ı":
            bp = BoundsPen(gs)
            gs[nom].draw(bp)
            xmin, _, xmax, _ = bp.bounds
            cote = (xmax - xmin) * 1.08
            cx = x + (xmin + xmax) / 2
            point = (cx - cote / 2, asc - xh - cote * 1.55, cote)
        x += hmtx[nom][0] + approche
    largeur = x - approche
    return " ".join(chemins), largeur, asc, xh, point, font["head"].unitsPerEm


def svg_logotype(font_path, hauteur_px, couleur=LIN, couleur_point=INFRAROUGE):
    d, larg, asc, xh, (px, py, cote), upm = logotype(font_path)
    desc = 0.24 * upm
    h_unites = asc + desc
    echelle = hauteur_px / h_unites
    corps = (f'<g transform="scale({echelle:.6f})"><path d="{d}" fill="{couleur}"/>'
             f'<rect x="{px:.1f}" y="{py:.1f}" width="{cote:.1f}" height="{cote:.1f}" fill="{couleur_point}"/></g>')
    return corps, larg * echelle, hauteur_px, (asc - xh) * echelle, asc * echelle


def lockup(font_path, hauteur_mot=120, couleur=LIN, mono=None, compact=False):
    """Symbole + logotype côte à côte, alignés sur la hauteur d'x."""
    corps, lw, lh, haut_x, ligne_base = svg_logotype(font_path, hauteur_mot, couleur,
                                                       INFRAROUGE if not mono else mono)
    h_sym = ligne_base - haut_x * 0.0
    if compact:
        rects, sw = symbole(9, largeur=h_sym * 0.11, ecart=h_sym * 0.07, hauteur=h_sym * 0.78,
                            allumees=ALLUMEES_9, mono=mono, y0=ligne_base - h_sym * 0.78)
    else:
        rects, sw = symbole(27, largeur=h_sym * 0.045, ecart=h_sym * 0.028, hauteur=h_sym * 0.78,
                            mono=mono, y0=ligne_base - h_sym * 0.78)
    marge = hauteur_mot * 0.22
    total_w = sw + marge + lw
    svg = (f'{rects}<g transform="translate({sw + marge:.2f},0)">{corps}</g>')
    return svg, total_w, lh


def enveloppe(contenu, w, h, label, fond=None):
    fond_rect = f'<rect width="{w:.0f}" height="{h:.0f}" fill="{fond}"/>' if fond else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
            f'viewBox="0 0 {w:.2f} {h:.2f}" role="img" aria-label="{label}">{fond_rect}{contenu}</svg>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    contenu, w, h = lockup(a.font, 120)
    (a.out / "triage_logo_sombre.svg").write_text(enveloppe(contenu, w, h, "triage"))
    contenu, w, h = lockup(a.font, 120, couleur=NUIT, mono=NUIT)
    (a.out / "triage_logo_mono.svg").write_text(enveloppe(contenu, w, h, "triage"))
    contenu, w, h = lockup(a.font, 40, compact=True)
    (a.out / "triage_logo_compact.svg").write_text(enveloppe(contenu, w, h, "triage"))
    rects, sw = symbole(27, largeur=40, ecart=16, hauteur=520)
    (a.out / "triage_symbole.svg").write_text(enveloppe(rects, sw, 520, "27 bandes spectrales, un tiers allumées"))
    print("écrit :", ", ".join(p.name for p in sorted(a.out.glob("triage_*.svg"))))


if __name__ == "__main__":
    main()
