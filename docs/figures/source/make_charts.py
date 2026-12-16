"""Génère les graphiques (HTML + SVG) de la soutenance et du README.

Les chiffres viennent des sorties rapportées par l'équipe :
- partie 1 : RL_different_costs.docx (test, 580 objets) ;
- partie 2 : tableau du README de waste-picking-sim (benchmark, 60 déchets par condition).
Rendu en PNG avec Chromium (Node + Playwright), depuis docs/figures/source :

    python make_charts.py && node render.cjs html .. 2

Polices (facultatif, sinon Arial) : Inter et Space Grotesk (OFL), à déposer dans
docs/figures/source/fonts/ sous les noms Inter[opsz,wght].ttf et SpaceGrotesk[wght].ttf.
"""
from pathlib import Path

OUT = Path(__file__).parent / "html"
OUT.mkdir(exist_ok=True)
FONTS = Path(__file__).parent / "fonts"

PAPER = "#F5F4EF"
INK = "#13222B"
BODY = "#45535D"
MUTED = "#5B6870"
GRID = "#DDE1D9"
AXIS = "#B9C0B7"
REF = "#5B6870"
BLUE = "#2B5FAE"    # RGB
ORANGE = "#B0431A"  # SWIR
GREEN = "#1E7F5E"   # agent RL
GRAY_SERIES = "#9AA3A8"


def fr(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def page(svg, w, h):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: 'Inter'; src: url('file://{FONTS}/Inter[opsz,wght].ttf'); font-weight: 100 900; }}
@font-face {{ font-family: 'Space Grotesk'; src: url('file://{FONTS}/SpaceGrotesk[wght].ttf'); font-weight: 300 700; }}
html, body {{ margin: 0; padding: 0; background: {PAPER}; }}
svg {{ display: block; }}
text {{ font-family: 'Inter', Arial, sans-serif; font-size: 24px; fill: {MUTED}; }}
.t-title {{ font-family: 'Space Grotesk', Arial, sans-serif; font-weight: 600; font-size: 28px; fill: {INK}; }}
.t-ink {{ fill: {INK}; }}
.t-strong {{ fill: {INK}; font-weight: 600; }}
.t-num {{ font-variant-numeric: tabular-nums; }}
</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{svg}</svg>
</body></html>"""


def dot(x, y, color, r=8):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 2}" fill="{PAPER}"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')


def text(x, y, s, anchor="start", cls="", size=None, weight=None, fill=None):
    attrs = f'x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"'
    if cls:
        attrs += f' class="{cls}"'
    style = []
    if size:
        style.append(f"font-size:{size}px")
    if weight:
        style.append(f"font-weight:{weight}")
    if fill:
        style.append(f"fill:{fill}")
    if style:
        attrs += f' style="{";".join(style)}"'
    return f"<text {attrs}>{s}</text>"


def legend(items, x, y):
    """items: (kind, color, label); kind in dot|line|dash|dotline."""
    out, cx = [], x
    for kind, color, label in items:
        if kind == "dot":
            out.append(dot(cx + 9, y - 8, color, r=8))
            cx += 28
        elif kind == "dotline":
            out.append(f'<line x1="{cx}" y1="{y - 8}" x2="{cx + 36}" y2="{y - 8}" stroke="{color}" stroke-width="2.5" stroke-linecap="round"/>')
            out.append(dot(cx + 18, y - 8, color, r=8))
            cx += 48
        elif kind == "line":
            out.append(f'<line x1="{cx}" y1="{y - 8}" x2="{cx + 36}" y2="{y - 8}" stroke="{color}" stroke-width="2.5" stroke-linecap="round"/>')
            cx += 48
        elif kind == "dash":
            out.append(f'<line x1="{cx}" y1="{y - 8}" x2="{cx + 36}" y2="{y - 8}" stroke="{color}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            cx += 48
        out.append(text(cx, y, label, cls="t-ink"))
        cx += int(len(label) * 12.4) + 34
    return "".join(out)


# ---------------------------------------------------------------- partie 1
def chart_p1():
    W, H = 1664, 548
    legend_y = 30
    items = [("dot", BLUE, "Toujours RGB"),
             ("dotline", GREEN, "Agent RL (étiquette : coût du SWIR)"),
             ("dot", ORANGE, "Toujours SWIR"),
             ("dash", REF, "Même part de SWIR, objets tirés au hasard")]
    svg = [legend(items, 0, legend_y)]
    panels = [
        ("Précision", {"rgb": 0.733, "swir": 0.833,
                       "agent": [(21.0, 0.802, "0,2"), (34.0, 0.819, "0,1"), (66.6, 0.814, "0,05")]}),
        ("Précision équilibrée (6 classes pesées pareil)", {"rgb": 0.610, "swir": 0.793,
                       "agent": [(21.0, 0.694, "0,2"), (34.0, 0.732, "0,1"), (66.6, 0.739, "0,05")]}),
    ]
    pw, gap, top = 792, 80, 64
    for i, (title, d) in enumerate(panels):
        ox = i * (pw + gap)
        x0, x1 = ox + 84, ox + pw - 28
        y0, y1 = top + 56, H - 84
        lo, hi = 0.55, 0.85

        def X(v):
            return x0 + (v + 5) / 110 * (x1 - x0)

        def Y(v):
            return y0 + (hi - v) / (hi - lo) * (y1 - y0)

        svg.append(text(ox, top + 22, title, cls="t-title"))
        for t in (0.6, 0.7, 0.8):
            svg.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x1}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
            svg.append(text(x0 - 14, Y(t) + 8, fr(t, 2), anchor="end", cls="t-num"))
        svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{AXIS}" stroke-width="1"/>')
        for t in (0, 25, 50, 75, 100):
            svg.append(text(X(t), y1 + 34, f"{t}&#160;%", anchor="middle", cls="t-num"))
        svg.append(text((x0 + x1) / 2, y1 + 72, "Part des objets envoyés à la caméra SWIR", anchor="middle"))
        # référence : même part de SWIR tirée au hasard (espérance linéaire)
        svg.append(f'<line x1="{X(0):.1f}" y1="{Y(d["rgb"]):.1f}" x2="{X(100):.1f}" y2="{Y(d["swir"]):.1f}" stroke="{REF}" stroke-width="1.5" stroke-dasharray="6 4"/>')
        # agent
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b, _ in d["agent"])
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{GREEN}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        svg.append(dot(X(0), Y(d["rgb"]), BLUE))
        svg.append(dot(X(100), Y(d["swir"]), ORANGE))
        for a, b, lab in d["agent"]:
            svg.append(dot(X(a), Y(b), GREEN))
            svg.append(text(X(a), Y(b) - 20, lab, anchor="middle", cls="t-ink"))
        # valeurs : extrémités et coût 0,1
        svg.append(text(X(0) + 16, Y(d["rgb"]) + 38, fr(d["rgb"]), cls="t-strong t-num"))
        svg.append(text(X(100) - 6, Y(d["swir"]) - 22, fr(d["swir"]), anchor="middle", cls="t-strong t-num"))
        a, b, _ = d["agent"][1]
        svg.append(text(X(a) + 24, Y(b) - 20, "→&#160;" + fr(b), cls="t-strong t-num"))
    return page("".join(svg), W, H), W, H


# ---------------------------------------------------------------- partie 2
def chart_p2():
    W, H = 1664, 568
    panels = [
        ("Vitesse du tapis", "m/s", [0.15, 0.25, 0.35, 0.5], [90, 85, 75, 73], None,
         [(0.15, "0,15"), (0.25, "0,25"), (0.35, "0,35"), (0.5, "0,5")], (0.10, 0.55)),
        ("Intervalle entre déchets", "s", [2.5, 3, 4, 5], [63, 72, 85, 97], None,
         [(2.5, "2,5"), (3, "3"), (4, "4"), (5, "5")], (2.2, 5.3)),
        ("Bruit de position", "cm", [0, 0.5, 1, 2], [85, 83, 82, 67], None,
         [(0, "0"), (0.5, "0,5"), (1, "1"), (2, "2")], (-0.2, 2.2)),
        ("Latence", "s, tapis à 0,5 m/s", [0, 0.05, 0.1, 0.2], [73, 73, 73, 48], None,
         [(0, "0"), (0.05, "0,05"), (0.1, "0,1"), (0.2, "0,2")], (-0.02, 0.22)),
        ("Erreur de classe", "% des déchets", [0, 10, 20, 30], [85, 80, 72, 60], [85, 87, 85, 85],
         [(0, "0"), (10, "10"), (20, "20"), (30, "30")], (-3, 33)),
    ]
    svg = [text(0, 28, "Déchets triés dans le bon bac (%). Un paramètre varie à la fois ; référence : tapis à 0,25 m/s, un déchet toutes les 4 s.", fill=INK)]
    gap = 28
    first_w = 356
    other_w = (W - first_w - 4 * gap) / 4
    lo, hi = 40, 100
    ox = 0
    for i, (title, unit, xs, ys, ys2, ticks, (xmin, xmax)) in enumerate(panels):
        pw = first_w if i == 0 else other_w
        x0 = ox + (64 if i == 0 else 0)
        x1 = ox + pw - 14
        y0, y1 = 156, H - 64

        def X(v):
            return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)

        def Y(v):
            return y0 + (hi - v) / (hi - lo) * (y1 - y0)

        tx = x0
        svg.append(text(tx, 84, title, cls="t-title", size=26))
        svg.append(text(tx, 116, unit, size=24))
        for t in (40, 60, 80, 100):
            svg.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x1:.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
            if i == 0:
                svg.append(text(x0 - 12, Y(t) + 8, f"{t}", anchor="end", cls="t-num"))
        svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1:.1f}" y2="{y1}" stroke="{AXIS}" stroke-width="1"/>')
        for v, lab in ticks:
            svg.append(text(X(v), y1 + 34, lab, anchor="middle", cls="t-num"))
        if title.startswith("Intervalle"):
            xc = X(3.7)
            svg.append(f'<line x1="{xc:.1f}" y1="{y0 - 8}" x2="{xc:.1f}" y2="{y1}" stroke="{REF}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            svg.append(text(xc - 10, y0 + 18, "cycle", anchor="end", size=24, fill=INK))
            svg.append(text(xc - 10, y0 + 46, "3,7&#160;s", anchor="end", size=24, fill=INK))
        if ys2:
            pts2 = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys2))
            svg.append(f'<polyline points="{pts2}" fill="none" stroke="{GRAY_SERIES}" stroke-width="2.5" stroke-linejoin="round"/>')
            for a, b in zip(xs, ys2):
                svg.append(dot(X(a), Y(b), GRAY_SERIES, r=6))
            svg.append(text(X(xs[-1]), Y(ys2[-1]) - 22, "saisi", anchor="end", fill=INK))
        pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, ys))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>')
        for a, b in zip(xs, ys):
            svg.append(dot(X(a), Y(b), INK, r=7))
        # valeurs : la plus haute et la plus basse
        imax = max(range(len(ys)), key=lambda k: ys[k])
        imin = min(range(len(ys)), key=lambda k: ys[k])
        for k, dy in ((imax, -20), (imin, 40)):
            anchor = "start" if k == 0 else ("end" if k == len(xs) - 1 else "middle")
            dx = 4 if anchor == "start" else (-4 if anchor == "end" else 0)
            if ys2 and k == imax:
                continue
            svg.append(text(X(xs[k]) + dx, Y(ys[k]) + dy, f"{ys[k]}&#160;%", anchor=anchor, cls="t-strong t-num"))
        if ys2:
            svg.append(text(X(xs[-1]) - 4, Y(ys[-1]) - 70, "trié", anchor="end", fill=INK))
        ox += pw + gap
    return page("".join(svg), W, H), W, H


# ---------------------------------------------------------------- lien
def chart_lien():
    W, H = 1000, 600
    x0, x1, y0, y1 = 92, W - 36, 96, H - 92
    xmin, xmax, lo, hi = -1.5, 32, 50, 95

    def X(v):
        return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)

    def Y(v):
        return y0 + (hi - v) / (hi - lo) * (y1 - y0)

    svg = []
    items = [("dotline", INK, "Trié dans le bon bac (simulé, partie 2)"), ("line", GRAY_SERIES, "Saisi (simulé)")]
    svg.append(legend(items, 4, 30))
    svg.append(text(4, 70, "Placés par interpolation :", fill=INK))
    items2 = [("dot", BLUE, "RGB seul"), ("dot", GREEN, "Agent, coût 0,1"), ("dot", ORANGE, "SWIR toujours")]
    svg.append(legend(items2, 300, 70))
    for t in (50, 60, 70, 80, 90):
        svg.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x1}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(text(x0 - 14, Y(t) + 8, f"{t}&#160;%", anchor="end", cls="t-num"))
    svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{AXIS}" stroke-width="1"/>')
    for t in (0, 10, 20, 30):
        svg.append(text(X(t), y1 + 34, f"{t}&#160;%", anchor="middle", cls="t-num"))
    svg.append(text((x0 + x1) / 2, y1 + 74, "Taux d’erreur de classification", anchor="middle"))
    xs, sorted_, grasped = [0, 10, 20, 30], [85, 80, 72, 60], [85, 87, 85, 85]
    pts2 = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, grasped))
    svg.append(f'<polyline points="{pts2}" fill="none" stroke="{GRAY_SERIES}" stroke-width="2.5" stroke-linejoin="round"/>')
    for a, b in zip(xs, grasped):
        svg.append(dot(X(a), Y(b), GRAY_SERIES, r=6))
    pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(xs, sorted_))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round"/>')
    for a, b in zip(xs, sorted_):
        svg.append(dot(X(a), Y(b), INK, r=6))

    def interp(e):
        for (xa, ya), (xb, yb) in zip(zip(xs, sorted_), zip(xs[1:], sorted_[1:])):
            if xa <= e <= xb:
                return ya + (e - xa) / (xb - xa) * (yb - ya)
        raise ValueError(e)

    strategies = [("RGB seul", 100 * (1 - 0.733), BLUE),
                  ("Agent, coût 0,1", 100 * (1 - 0.819), GREEN),
                  ("SWIR toujours", 100 * (1 - 0.833), ORANGE)]
    est = {}
    for name, e, col in strategies:
        v = interp(e)
        est[name] = (e, v)
        svg.append(dot(X(e), Y(v), col, r=11))
    # étiquettes avec traits de rappel
    e, v = est["RGB seul"]
    svg.append(f'<line x1="{X(e):.1f}" y1="{Y(v) + 14:.1f}" x2="{X(e):.1f}" y2="{Y(v) + 52:.1f}" stroke="{MUTED}" stroke-width="1"/>')
    svg.append(text(X(e), Y(v) + 82, f"≈&#160;{v:.0f}&#160;%", anchor="middle", cls="t-strong t-num"))
    e, v = est["SWIR toujours"]
    svg.append(f'<line x1="{X(e):.1f}" y1="{Y(v) - 14:.1f}" x2="{X(e) - 60:.1f}" y2="{Y(v) - 60:.1f}" stroke="{MUTED}" stroke-width="1"/>')
    svg.append(text(X(e) - 66, Y(v) - 66, f"≈&#160;{v:.0f}&#160;%", anchor="end", cls="t-strong t-num"))
    e, v = est["Agent, coût 0,1"]
    svg.append(f'<line x1="{X(e) + 10:.1f}" y1="{Y(v) + 10:.1f}" x2="{X(e) + 50:.1f}" y2="{Y(v) + 50:.1f}" stroke="{MUTED}" stroke-width="1"/>')
    svg.append(text(X(e) + 56, Y(v) + 70, f"≈&#160;{v:.0f}&#160;%", cls="t-strong t-num"))
    return page("".join(svg), W, H), W, H, est


if __name__ == "__main__":
    import json
    html, w, h = chart_p1()
    (OUT / "p1_compromis.html").write_text(html, encoding="utf8")
    html, w2, h2 = chart_p2()
    (OUT / "p2_benchmark.html").write_text(html, encoding="utf8")
    html, w3, h3, est = chart_lien()
    (OUT / "lien_estimation.html").write_text(html, encoding="utf8")
    sizes = {"p1_compromis": [w, h], "p2_benchmark": [w2, h2], "lien_estimation": [w3, h3]}
    (OUT / "sizes.json").write_text(json.dumps(sizes))
    print(json.dumps({k: (round(e, 1), round(v, 1)) for k, (e, v) in est.items()}, ensure_ascii=False))
