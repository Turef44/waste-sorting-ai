"""Construction de la scène MuJoCo : bras UR5e + ventouse, convoyeur, bacs et déchets.

Repère monde : le socle du robot est à l'origine, le tapis défile selon +x devant le robot (y > 0),
les bacs sont derrière le robot (y < 0). Le dessus du tapis est à z = 0.
"""
import re
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass

import mujoco
import numpy as np

from .assets import UR5E_DIR, ur5e_available
from .catalog import WasteSpec

KEEP_XML = False       # True : garde les fichiers XML générés (dossier temporaire affiché par le système)

BELT_Y = 0.40          # centre du tapis
BELT_HALF_W = 0.25     # demi-largeur
BELT_HALF_L = 1.30     # demi-longueur
BELT_TOP = 0.0
SPAWN_X = -1.15        # entrée des déchets
EXIT_X = 1.20          # au-delà : déchet perdu
BIN_NAMES = ["plastique", "carton", "bourrage"]
BIN_POS = {"plastique": (-0.50, -0.14), "carton": (0.0, -0.46), "bourrage": (0.50, -0.14)}
BIN_HALF = 0.15
BIN_TOP = -0.10
PARK_Z = -0.70         # déchets en attente : sous le tapis, sur une étagère invisible

CUP_RADIUS = 0.025
CUP_HALF_LEN = 0.03
SUCTION_FORCE = 50.0   # N, force de maintien d'une ventouse Ø50 mm parfaitement étanche (voir gripper.py)

SUCTION_XML = f"""
                  <site name="attachment_site" pos="0 0.1 0" quat="-1 1 0 0"/>
                  <body name="cup" pos="0 0.1 0" quat="-1 1 0 0">
                    <inertial mass="0.05" pos="0 0 {CUP_HALF_LEN}" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom name="cup_stem" type="cylinder" size="0.012 0.02" pos="0 0 0.02" rgba="0.2 0.2 0.2 1"
                          contype="0" conaffinity="0" group="1"/>
                    <geom name="cup" type="cylinder" size="{CUP_RADIUS} 0.008" pos="0 0 0.052" rgba="0.9 0.35 0.1 1"
                          contype="2" conaffinity="0" margin="0.004" gap="0.004" friction="1.2 0.02 0.002"/>
                    <site name="tcp" pos="0 0 0.060" size="0.004" rgba="1 0 0 1"/>
                  </body>"""


@dataclass
class SceneInfo:
    model: mujoco.MjModel
    waste_bodies: list          # noms des corps déchets, dans l'ordre d'apparition
    specs: list                 # WasteSpec correspondants


def _robot_xml() -> str:
    if not ur5e_available():
        raise FileNotFoundError("Modèle UR5e absent : lancez d'abord `python scripts/fetch_assets.py`.")
    xml = (UR5E_DIR / "ur5e.xml").read_text()
    xml = re.sub(r'\s*<site name="attachment_site"[^/]*/>', SUCTION_XML, xml)
    xml = re.sub(r"<keyframe>.*?</keyframe>", "", xml, flags=re.S)
    return xml


def _waste_xml(i: int, s: WasteSpec) -> str:
    r, g, b, a = (np.clip(c, 0, 1) ** 0.6 for c in s.rgba)   # couleur réelle, éclaircie pour l'affichage
    if s.shape == "box":
        geom = f'type="box" size="{s.length/2:.4f} {s.width/2:.4f} {s.thickness/2:.4f}"'
    elif s.shape == "ellipsoid":
        geom = f'type="ellipsoid" size="{s.length/2:.4f} {s.width/2:.4f} {s.thickness/2:.4f}"'
    else:  # capsule couchée selon x
        geom = f'type="capsule" size="{s.width/2:.4f} {max(s.length/2 - s.width/2, 0.005):.4f}" quat="0.7071 0 0.7071 0"'
    park = (2.0 + 0.4 * i, -1.5, PARK_Z)
    return (f'<body name="waste{i}" pos="{park[0]} {park[1]} {park[2]}">'
            f'<freejoint name="waste{i}_free"/>'
            f'<geom name="waste{i}" {geom} mass="{s.mass:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" '
            f'friction="0.9 0.01 0.001" condim="4" priority="1" contype="1" conaffinity="3"/></body>')


def build_scene(specs: list, timestep: float = 0.002) -> SceneInfo:
    # les fichiers XML générés vont dans un dossier temporaire du système (jamais dans le dépôt),
    # avec un chemin absolu vers les maillages du robot
    robot = _robot_xml().replace('meshdir="assets"', f'meshdir="{(UR5E_DIR / "assets").as_posix()}"')
    tmp = tempfile.mkdtemp(prefix="wastesim_")
    gen_robot = Path(tmp) / "robot.xml"
    gen_robot.write_text(robot)
    bins = []
    for name, (bx, by) in BIN_POS.items():
        h, t, d = BIN_HALF, 0.006, 0.10
        zc = BIN_TOP - d
        col = {"plastique": "0.95 0.8 0.1 1", "carton": "0.35 0.55 0.95 1", "bourrage": "0.8 0.25 0.25 1"}[name]
        bins.append(f"""
    <body name="bin_{name}" pos="{bx} {by} {zc}">
      <geom type="box" size="{h} {h} {t}" pos="0 0 {-d}" rgba="{col}"/>
      <geom type="box" size="{h} {t} {d}" pos="0 {h} 0" rgba="{col}"/>
      <geom type="box" size="{h} {t} {d}" pos="0 {-h} 0" rgba="{col}"/>
      <geom type="box" size="{t} {h} {d}" pos="{h} 0 0" rgba="{col}"/>
      <geom type="box" size="{t} {h} {d}" pos="{-h} 0 0" rgba="{col}"/>
      <site name="bin_{name}" pos="0 0 {d + 0.25}" size="0.01" rgba="0 0 0 0"/>
    </body>""")
    wastes = "\n    ".join(_waste_xml(i, s) for i, s in enumerate(specs))
    # une liaison "soudure" par déchet, inactive : la ventouse l'active quand l'étanchéité est faite
    welds = "\n    ".join(f'<weld name="grip{i}" body1="cup" body2="waste{i}" active="false" solref="0.005 1"/>'
                           for i in range(len(specs)))
    scene = f"""<mujoco model="waste_picking">
  <include file="{gen_robot.name}"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <statistic center="0 0.2 0" extent="1.4"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/><global azimuth="135" elevation="-30" offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.8 0.85" rgb2="0.25 0.28 0.3" width="512" height="512"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.35 0.35 0.37" rgb2="0.3 0.3 0.32" width="300" height="300"/>
    <material name="floor" texture="floor" texrepeat="6 6"/>
    <texture name="belt" type="2d" builtin="checker" rgb1="0.42 0.45 0.44" rgb2="0.38 0.41 0.40" width="64" height="64"/>
    <material name="belt" texture="belt" texrepeat="26 5"/>
  </asset>
  <worldbody>
    <light pos="0 0.3 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 -0.85" material="floor"/>
    <geom name="pedestal" type="cylinder" size="0.09 0.42" pos="0 0 -0.43" rgba="0.3 0.3 0.33 1"/>
    <geom name="belt" type="box" size="{BELT_HALF_L} {BELT_HALF_W} 0.02" pos="0 {BELT_Y} {BELT_TOP - 0.02}" material="belt" condim="1" priority="2"/>
    <geom type="box" size="{BELT_HALF_L} 0.015 0.03" pos="0 {BELT_Y - BELT_HALF_W - 0.015} 0.01" rgba="0.55 0.55 0.6 1"/>
    <geom type="box" size="{BELT_HALF_L} 0.015 0.03" pos="0 {BELT_Y + BELT_HALF_W + 0.015} 0.01" rgba="0.55 0.55 0.6 1"/>
    <geom type="box" size="{BELT_HALF_L} {BELT_HALF_W} 0.4" pos="0 {BELT_Y} -0.44" rgba="0.25 0.25 0.28 1"/>
    <geom name="park_shelf" type="box" size="6 0.3 0.01" pos="5 -1.5 {PARK_Z - 0.2}" rgba="0 0 0 0"/>
    {''.join(bins)}
    {wastes}
  </worldbody>
  <equality>
    {welds}
  </equality>
</mujoco>"""
    gen_scene = Path(tmp) / "scene.xml"
    gen_scene.write_text(scene)
    try:
        model = mujoco.MjModel.from_xml_path(str(gen_scene))
    finally:
        if not KEEP_XML:
            shutil.rmtree(tmp, ignore_errors=True)
    return SceneInfo(model=model, waste_bodies=[f"waste{i}" for i in range(len(specs))], specs=specs)


HOME_Q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
