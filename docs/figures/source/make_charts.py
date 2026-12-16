"""Graphiques du README et des slides, dans l'identité « triage » (fond nuit, accent infrarouge).

Les chiffres viennent des fichiers de résultats du dépôt :
- partie1/results/resultats_couts.csv (580 objets de test) ;
- le tableau du benchmark de la partie 2 (partie2/results/benchmark_summary.csv) ;
- lien/results/bout_en_bout_taux_erreur.csv (simulation de bout en bout).

Rendu en PNG avec Chromium (Node + Playwright), depuis docs/figures/source :

    python make_charts.py && node render.cjs html .. 2

Polices (SIL OFL) : Geist et Geist Mono, à déposer dans docs/figures/source/fonts/ sous les noms
Geist[wght].ttf et GeistMono[wght].ttf (sinon, police de repli du système).
"""
import csv
import json
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[2]
OUT = ICI / "html"
FONTS = ICI / "fonts"

NUIT, TRAIT, GRILLE = "#0B0E13", "#3A4250", "#1E242D"
BRUME, LIN = "#8E98A6", "#ECE7DD"
INFRAROUGE = "#FF5B37"
NEUTRE = "#B9C0CA"   # stratégies fixes : présentes, mais en retrait


def fr(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def page(svg, w, h):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: 'Geist'; src: url('file://{FONTS}/Geist[wght].ttf'); font-weight: 100 900; }}
@font-face {{ font-family: 'Geist Mono'; src: url('file://{FONTS}/GeistMono[wght].ttf'); font-weight: 100 900; }}
html, body {{ margin: 0; padding: 0; background: {NUIT}; }}
svg {{ display: block; }}
text {{ font-family: 'Geist Mono', monospace; font-size: 24px; fill: {BRUME}; }}
.titre {{ font-family: 'Geist', Arial, sans-serif; font-weight: 600; font-size: 30px; fill: {LIN}; }}
.lin {{ fill: {LIN}; }}
.fort {{ fill: {LIN}; font-weight: 600; }}
.ir {{ fill: {INFRAROUGE}; font-weight: 600; }}
.sans {{ font-family: 'Geist', Arial, sans-serif; }}
</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{svg}</svg>
</body></html>"""


def point(x, y, couleur, r=8, creux=False):
    anneau = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 3}" fill="{NUIT}"/>'
    if creux:
        return anneau + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 1}" fill="{NUIT}" stroke="{couleur}" stroke-width="3"/>'
    return anneau + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{couleur}"/>'


def t(x, y, s, ancre="start", cls="", taille=None, couleur=None):
    style = ";".join(v for v in (f"font-size:{taille}px" if taille else "", f"fill:{couleur}" if couleur else "") if v)
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{ancre}"' + (f' class="{cls}"' if cls else "")
            + (f' style="{style}"' if style else "") + f">{s}</text>")


def legende(items, x, y):
    out, cx = [], x
    for genre, couleur, label in items:
        if genre == "point":
            out.append(point(cx + 9, y - 8, couleur, r=8))
            cx += 30
        elif genre == "creux":
            out.append(point(cx + 9, y - 8, couleur, r=8, creux=True))
            cx += 30
        elif genre == "ligne":
            out.append(f'<line x1="{cx}" y1="{y - 8}" x2="{cx + 36}" y2="{y - 8}" stroke="{couleur}" stroke-width="3"/>')
            out.append(point(cx + 18, y - 8, couleur, r=7))
            cx += 50
        elif genre == "tirets":
            out.append(f'<line x1="{cx}" y1="{y - 8}" x2="{cx + 36}" y2="{y - 8}" stroke="{couleur}" stroke-width="2" stroke-dasharray="6 5"/>')
            cx += 50
        out.append(t(cx, y, label, cls="lin sans"))
        cx += int(len(label) * 12.2) + 40
    return "".join(out)


# ---------------------------------------------------------------- partie 1
def lire_partie1():
    lignes = list(csv.DictReader(open(RACINE / "partie1" / "results" / "resultats_couts.csv")))
    rgb = next(r for r in lignes if r["strategie"] == "toujours_rgb")
    swir = next(r for r in lignes if r["strategie"] == "toujours_spectre")
    agents = sorted((r for r in lignes if r["strategie"] == "agent_rl"), key=lambda r: float(r["part_swir_pct"]))
    return rgb, swir, agents


def chart_p1():
    W, H = 1664, 540
    rgb, swir, agents = lire_partie1()
    items = [("creux", NEUTRE, "Toujours RGB"), ("point", NEUTRE, "Toujours SWIR"),
             ("ligne", INFRAROUGE, "Agent triage (étiquette : coût du SWIR)"),
             ("tirets", BRUME, "Même part de SWIR, objets tirés au hasard")]
    svg = [legende(items, 4, 28)]
    panneaux = [("Précision", "precision"), ("Précision équilibrée (6 classes pesées pareil)", "precision_equilibree")]
    pw, gap, top = 792, 80, 62
    for i, (titre, cle) in enumerate(panneaux):
        ox = i * (pw + gap)
        x0, x1, y0, y1 = ox + 92, ox + pw - 30, top + 66, H - 86
        lo, hi = 0.55, 0.85

        def X(v):
            return x0 + (v + 5) / 110 * (x1 - x0)

        def Y(v):
            return y0 + (hi - v) / (hi - lo) * (y1 - y0)

        svg.append(t(ox, top + 26, titre, cls="titre"))
        for v in (0.6, 0.7, 0.8):
            svg.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{GRILLE}" stroke-width="1.5"/>')
            svg.append(t(x0 - 16, Y(v) + 8, fr(v, 2), ancre="end"))
        svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{TRAIT}" stroke-width="1.5"/>')
        for v in (0, 25, 50, 75, 100):
            svg.append(t(X(v), y1 + 36, f"{v}&#160;%", ancre="middle"))
        svg.append(t((x0 + x1) / 2, y1 + 76, "objets envoyés à la caméra SWIR", ancre="middle"))
        a, b = float(rgb[cle]), float(swir[cle])
        svg.append(f'<line x1="{X(0):.1f}" y1="{Y(a):.1f}" x2="{X(100):.1f}" y2="{Y(b):.1f}" stroke="{BRUME}" stroke-width="2" stroke-dasharray="6 5"/>')
        pts = [(float(r["part_swir_pct"]), float(r[cle]), r["cout_swir"].replace(".", ",")) for r in agents]
        svg.append('<polyline points="' + " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v, _ in pts)
                   + f'" fill="none" stroke="{INFRAROUGE}" stroke-width="3" stroke-linejoin="round"/>')
        svg.append(point(X(0), Y(a), NEUTRE, creux=True))
        svg.append(point(X(100), Y(b), NEUTRE))
        for p, v, lab in pts:
            svg.append(point(X(p), Y(v), INFRAROUGE, r=9))
            svg.append(t(X(p), Y(v) - 22, lab, ancre="middle", cls="lin"))
        svg.append(t(X(0) + 18, Y(a) + 40, fr(a), cls="fort"))
        svg.append(t(X(100) - 6, Y(b) - 24, fr(b), ancre="middle", cls="fort"))
        p, v, _ = next(x for x in pts if x[2] == "0,1")
        svg.append(t(X(p) + 26, Y(v) - 22, "→&#160;" + fr(v), cls="ir"))
    return page("".join(svg), W, H), W, H


# ---------------------------------------------------------------- partie 2
def chart_p2():
    W, H = 1664, 560
    panneaux = [
        ("Vitesse du tapis", "m/s", [0.15, 0.25, 0.35, 0.5], [90, 85, 75, 73], None,
         [(0.15, "0,15"), (0.5, "0,5")], (0.10, 0.55)),
        ("Cadence", "s entre deux déchets", [2.5, 3, 4, 5], [63, 72, 85, 97], None,
         [(2.5, "2,5"), (3, "3"), (4, "4"), (5, "5")], (2.2, 5.3)),
        ("Bruit de position", "cm", [0, 0.5, 1, 2], [85, 83, 82, 67], None,
         [(0, "0"), (0.5, "0,5"), (1, "1"), (2, "2")], (-0.2, 2.2)),
        ("Latence", "s, tapis à 0,5 m/s", [0, 0.05, 0.1, 0.2], [73, 73, 73, 48], None,
         [(0, "0"), (0.1, "0,1"), (0.2, "0,2")], (-0.02, 0.22)),
        ("Erreur de classe", "% des déchets", [0, 10, 20, 30], [85, 80, 72, 60], [85, 87, 85, 85],
         [(0, "0"), (10, "10"), (20, "20"), (30, "30")], (-3, 33)),
    ]
    svg = [t(0, 28, "Déchets triés dans le bon bac (%). Un paramètre varie à la fois ; référence : tapis à 0,25 m/s, un déchet toutes les 4 s.", cls="lin sans")]
    gap, premier = 28, 360
    autre = (W - premier - 4 * gap) / 4
    lo, hi, ox = 40, 100, 0
    for i, (titre, unite, xs, ys, ys2, ticks, (xmin, xmax)) in enumerate(panneaux):
        pw = premier if i == 0 else autre
        x0, x1 = ox + (68 if i == 0 else 0), ox + pw - 14
        y0, y1 = 160, H - 66

        def X(v):
            return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)

        def Y(v):
            return y0 + (hi - v) / (hi - lo) * (y1 - y0)

        svg.append(t(x0, 86, titre, cls="titre", taille=28))
        svg.append(t(x0, 120, unite))
        for v in (40, 60, 80, 100):
            svg.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1:.1f}" y2="{Y(v):.1f}" stroke="{GRILLE}" stroke-width="1.5"/>')
            if i == 0:
                svg.append(t(x0 - 14, Y(v) + 8, f"{v}", ancre="end"))
        svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1:.1f}" y2="{y1}" stroke="{TRAIT}" stroke-width="1.5"/>')
        for v, lab in ticks:
            svg.append(t(X(v), y1 + 36, lab, ancre="middle"))
        if titre.startswith("Cadence"):
            xc = X(3.7)
            svg.append(f'<line x1="{xc:.1f}" y1="{y0 - 10}" x2="{xc:.1f}" y2="{y1}" stroke="{INFRAROUGE}" stroke-width="2" stroke-dasharray="6 5"/>')
            svg.append(t(xc - 10, y0 + 18, "cycle", ancre="end", cls="ir"))
            svg.append(t(xc - 10, y0 + 46, "3,7&#160;s", ancre="end", cls="ir"))
        if ys2:
            svg.append('<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys2))
                       + f'" fill="none" stroke="{BRUME}" stroke-width="3" stroke-linejoin="round"/>')
            for a, b in zip(xs, ys2):
                svg.append(point(X(a), Y(b), BRUME, r=6))
            svg.append(t(X(xs[-1]), Y(ys2[-1]) - 22, "saisi", ancre="end"))
        svg.append('<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
                   + f'" fill="none" stroke="{LIN}" stroke-width="3" stroke-linejoin="round"/>')
        for a, b in zip(xs, ys):
            svg.append(point(X(a), Y(b), LIN, r=7))
        imax = max(range(len(ys)), key=lambda k: ys[k])
        imin = min(range(len(ys)), key=lambda k: ys[k])
        for k, dy in ((imax, -22), (imin, 42)):
            if ys2 and k == imax:
                continue
            ancre = "start" if k == 0 else ("end" if k == len(xs) - 1 else "middle")
            dx = 4 if ancre == "start" else (-4 if ancre == "end" else 0)
            if Y(ys[k]) + dy > y1 - 30:   # trop près de l'axe : à gauche du point
                ancre, dx, dy = "end", -18, 8
            svg.append(t(X(xs[k]) + dx, Y(ys[k]) + dy, f"{ys[k]}&#160;%", ancre=ancre, cls="fort"))
        if ys2:
            svg.append(t(X(xs[-1]) - 4, Y(ys[-1]) - 70, "trié", ancre="end", cls="lin"))
        ox += pw + gap
    return page("".join(svg), W, H), W, H


# ---------------------------------------------------------------- lien
NOMS = {
    "parfaite": ("Classe toujours juste", None),
    "toujours_rgb": ("Toujours RGB", "0 %"),
    "agent_rl_cout0.2": ("Agent, coût 0,2", "21 %"),
    "agent_rl_cout0.1": ("Agent, coût 0,1", "34 %"),
    "agent_rl_cout0.05": ("Agent, coût 0,05", "67 %"),
    "toujours_spectre": ("Toujours SWIR", "100 %"),
}


def chart_lien():
    lignes = list(csv.DictReader(open(RACINE / "lien" / "results" / "bout_en_bout_taux_erreur.csv")))
    W, H = 1000, 640
    x0, x1, y0 = 440, W - 40, 150
    lo, hi = 50, 95
    pas = 68

    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    svg = [t(0, 28, "Déchets dans le bon bac, simulation de bout en bout", cls="lin sans"),
           t(0, 64, "600 déchets par stratégie · moyenne et intervalle à 95 %")]
    y_bas = y0 + pas * len(lignes) - pas / 2 + 8
    for v in (50, 60, 70, 80, 90):
        svg.append(f'<line x1="{X(v):.1f}" y1="{y0 - 10}" x2="{X(v):.1f}" y2="{y_bas:.1f}" stroke="{GRILLE}" stroke-width="1.5"/>')
        svg.append(t(X(v), y_bas + 36, f"{v}&#160;%", ancre="middle"))
    for k, r in enumerate(lignes):
        y = y0 + pas * k + 20
        nom, swir = NOMS.get(r["strategie"], (r["strategie"], None))
        agent = r["strategie"].startswith("agent")
        couleur = INFRAROUGE if agent else (BRUME if r["strategie"] == "parfaite" else NEUTRE)
        svg.append(t(0, y + 8, nom, cls="lin sans" if not agent else "ir sans", taille=26))
        if swir:
            svg.append(t(400, y + 8, swir, ancre="end"))
        bas, haut, m = float(r["ic95_bas"]), float(r["ic95_haut"]), float(r["bon_bac_pct"])
        svg.append(f'<line x1="{X(bas):.1f}" y1="{y}" x2="{X(haut):.1f}" y2="{y}" stroke="{couleur}" stroke-width="3" stroke-linecap="round" opacity="0.55"/>')
        svg.append(point(X(m), y, couleur, r=10, creux=(r["strategie"] == "parfaite")))
        svg.append(t(X(haut) + 16, y + 8, f"{fr(m, 1)}&#160;%", cls="ir" if agent else "fort"))
    svg.append(t(400, y0 - 34, "SWIR", ancre="end"))
    svg.append(t(X(50), y0 - 34, "dans le bon bac"))
    return page("".join(svg), W, H), W, H


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tailles = {}
    for nom, fn in (("p1_compromis", chart_p1), ("p2_benchmark", chart_p2), ("lien_bout_en_bout", chart_lien)):
        try:
            html, w, h = fn()
        except FileNotFoundError as e:
            print("ignoré :", nom, "(", e.filename, "absent )")
            continue
        (OUT / f"{nom}.html").write_text(html, encoding="utf8")
        tailles[nom] = [w, h]
    (OUT / "sizes.json").write_text(json.dumps(tailles))
    print("pages :", ", ".join(tailles))
