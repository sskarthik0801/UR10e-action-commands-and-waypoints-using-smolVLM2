"""Set HOME and teach the system how the picture moves when the arm moves. No pointer, no marks.

    python home.py --no-move          # save where the arm is NOW as home (no motion)
    python home.py --calibrate-only   # keep home; nudge 3 cm in +x, +y (and back) -> pixels per metre
                                      # then go 10 cm UP and repeat -> camera-to-table distance + focal length
    python home.py --depth-only       # keep home + the 3 cm calibration, redo only the 10 cm-up part
    python home.py                    # save home AND calibrate

Why the "up" part: from one height you can't tell a big far table from a small near one. Measuring
the scale at two heights gives the real distance to the table, which measure.py needs for heights/sizes.

Before running: the camera should look straight down at the table, with room for the arm to move
3 cm in +x and +y and 10 cm up. Redo after changing home, the TCP/installation, or the camera mount.
run_camera.py must be running so pictures arrive (python run_camera.py --receive-only).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate import newest_image
from robot import Robot, fmt, load_config

HOME = Path(__file__).parent / "home.json"
STEP = 0.03  # m sideways nudge
DZ = 0.10    # m up, for the depth calibration


def image_shift(path_a, path_b):
    """How far the picture content moved from a to b, in pixels (dx right, dy down), and a 0..1 confidence."""
    a = cv2.imread(str(path_a), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    b = cv2.imread(str(path_b), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), confidence = cv2.phaseCorrelate(a, b, win)
    return np.array([dx, dy]), confidence


def fresh_image():
    return newest_image(after=time.time() + 0.4)  # +0.4 s: skip a picture that started while the arm was still settling


def nudge_jacobian(bot, base_pose, cfg):
    """From base_pose, move STEP in +x and +y (back each time). Returns J: J @ [dx_m, dy_m] = picture shift px."""
    J = np.zeros((2, 2))
    for axis, name in ((0, "x"), (1, "y")):
        before = fresh_image()
        nudged = list(base_pose)
        nudged[axis] += STEP
        print(f"   moving +{STEP * 100:.0f} cm in {name} ...")
        bot.move_linear(nudged, cfg["speed"], cfg["accel"])
        after = fresh_image()
        bot.move_linear(base_pose, cfg["speed"], cfg["accel"])
        shift, conf = image_shift(before, after)
        print(f"   picture moved {shift[0]:+.1f}, {shift[1]:+.1f} px (confidence {conf:.2f})")
        if np.linalg.norm(shift) < 5:
            raise SystemExit("   the picture did not move -- is this camera really on THIS arm? Not saving.")
        if conf < 0.1:
            print("   WARNING: low confidence -- table may be too plain. Put some objects in view and rerun.")
        J[:, axis] = shift / STEP
    return J


def calibrate(bot, home, cfg):
    J = nudge_jacobian(bot, home["home_pose"], cfg)
    sx, sy = np.linalg.norm(J, axis=0)
    angle = np.degrees(np.arccos(abs(J[:, 0] @ J[:, 1]) / (sx * sy)))
    print(f"   scale: {sx / 1000:.2f} px/mm (x move), {sy / 1000:.2f} px/mm (y move); angle between them {angle:.0f} deg")
    if abs(sx - sy) / max(sx, sy) > 0.2 or abs(angle - 90) > 15:
        print("   WARNING: expected similar scales and ~90 deg. Is the camera looking straight down? Rerun to check.")
    return J


def calibrate_depth(bot, home, cfg):
    """Scale s = f / Z (pixels per metre on the table). Measure it at home (s1) and DZ higher (s2):
    s1 = f/Z, s2 = f/(Z+DZ)  ->  Z = s2*DZ/(s1-s2),  f = s1*Z."""
    s1 = float(np.linalg.norm(np.array(home["J_px_per_m"]), axis=0).mean())
    up = list(home["home_pose"])
    up[2] += DZ
    print(f"   moving {DZ * 100:.0f} cm up ...")
    bot.move_linear(up, cfg["speed"], cfg["accel"])
    try:
        s2 = float(np.linalg.norm(nudge_jacobian(bot, up, cfg), axis=0).mean())
    finally:
        print("   back down to home ...")
        bot.move_linear(home["home_pose"], cfg["speed"], cfg["accel"])
    if s2 >= 0.98 * s1:
        raise SystemExit(f"   scale barely changed ({s1:.0f} -> {s2:.0f} px/m) -- can't compute depth. Not saving.")
    Z = s2 * DZ / (s1 - s2)
    f = s1 * Z
    print(f"   scale {s1 / 1000:.2f} -> {s2 / 1000:.2f} px/mm  =>  camera is {Z * 100:.1f} cm above the table "
          f"(focal length {f:.0f} px)")
    return Z, f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-move", action="store_true")
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--depth-only", action="store_true")
    args = p.parse_args()
    cfg = load_config()

    if args.calibrate_only or args.depth_only:
        home = json.loads(HOME.read_text())
        bot = Robot(cfg["robot_ip"])
        print("[home] saved home:", fmt(home["home_pose"]))
        if input("move to home first? [y/N] ").lower() != "y":
            return bot.close()
        bot.move_joints(home["home_joints"], cfg["joint_speed"], cfg["joint_accel"])
    else:
        bot = Robot(cfg["robot_ip"], control=not args.no_move)
        home = {"home_joints": bot.joints(), "home_pose": bot.tcp_pose()}
        HOME.write_text(json.dumps(home, indent=2))
        print("[home] saved the CURRENT position as home:", fmt(home["home_pose"]))
        if args.no_move:
            return bot.close()

    try:
        if not args.depth_only:
            if input(f"[home] calibrate now? The arm moves {STEP * 100:.0f} cm in +x, back, "
                     f"{STEP * 100:.0f} cm in +y, back, at {cfg['speed']} m/s [y/N] ").lower() != "y":
                return
            home["J_px_per_m"] = calibrate(bot, home, cfg).tolist()
            home["image_size"] = list(cv2.imread(str(fresh_image())).shape[1::-1])
            HOME.write_text(json.dumps(home, indent=2))
            print(f"[home] saved {HOME}")
        if input(f"[home] depth calibration? The arm moves {DZ * 100:.0f} cm UP, then {STEP * 100:.0f} cm in +x "
                 f"and +y (and back), then back down [y/N] ").lower() != "y":
            return
        home["table_depth_m"], home["focal_px"] = calibrate_depth(bot, home, cfg)
        HOME.write_text(json.dumps(home, indent=2))
        print(f"[home] saved {HOME}")
    finally:
        bot.close()


if __name__ == "__main__":
    main()
