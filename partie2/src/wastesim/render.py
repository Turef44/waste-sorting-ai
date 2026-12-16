"""Rendu hors écran (images et vidéos) de la scène."""
import mujoco
import numpy as np


def make_camera(azimuth=-60.0, elevation=-38.0, distance=1.85, lookat=(0.0, 0.12, -0.05)):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = lookat
    return cam


class Recorder:
    """À passer en `on_frame` à Episode.run : accumule les images."""

    def __init__(self, model, width=960, height=540, camera=None, overlay=True):
        self.r = mujoco.Renderer(model, height, width)
        self.cam = camera or make_camera()
        self.frames = []
        self.overlay = overlay

    def __call__(self, ep):
        self.r.update_scene(ep.d, self.cam)
        img = self.r.render().copy()
        if self.overlay:
            img = _annotate(img, ep)
        self.frames.append(img)

    def save(self, path, fps=30):
        import imageio.v2 as imageio
        if str(path).endswith(".gif"):
            imageio.mimsave(path, self.frames, duration=1 / fps, loop=0)
        else:
            imageio.mimsave(path, self.frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)


def _annotate(img, ep):
    try:
        import cv2
    except ImportError:
        return img
    done = [o for o in ep.outcome if o is not None]
    ok = sum(o == "correct_bin" for o in done)
    txt = [f"t = {ep.d.time:5.1f} s   tapis {ep.cfg.belt_speed:.2f} m/s",
           f"etat : {ep.ctrl.state}" + (f"  ->  {ep.per.labels.get(ep.ctrl.obj, '')}" if ep.ctrl.obj else ""),
           f"tries correctement : {ok}/{len(done)}"]
    img = np.ascontiguousarray(img)
    for i, s in enumerate(txt):
        cv2.putText(img, s, (14, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (14, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    return img
