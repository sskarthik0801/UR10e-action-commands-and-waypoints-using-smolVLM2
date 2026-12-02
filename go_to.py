"""Move the camera over an object so it's in the CENTER of the picture:   python go_to.py "water bottle"

  1. move to HOME (from home.json -- run home.py first)
  2. take a fresh IV3 picture, find the object (Grounding DINO + SmolVLM2 double check)
  3. move sideways (same height, same tool angle) to bring it to the picture center
  4. take a new picture and correct again, until it's within --tol pixels (max --iters times)

Options:
  --dry-run    do everything except connect to / move the robot (uses the newest picture)
  --tol 15     stop when the object is this many pixels from the center
  --iters 3    max correction moves

run_camera.py must be running so pictures arrive (python run_camera.py --receive-only).
(The old pointer/marks version is in go_to_pointer.py.)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from calibrate import newest_image
from home import HOME, fresh_image
from locate import ObjectLocator, draw
from robot import Robot, fmt, load_config

WORKSPACE = Path(__file__).parent / "workspace.json"


def load_home():
    home = json.loads(HOME.read_text())
    if "J_px_per_m" not in home:
        raise SystemExit("home.json has no calibration yet -- run: python home.py --calibrate-only")
    return home


def allowed(cfg, home, x, y, z=None):
    """Is a TCP target OK? With workspace.json (recorded by hand): inside its outline by at least
    workspace_inner_margin, and z within the recorded heights. Without it: within
    max_offset_from_home of home, at home height or above."""
    import cv2
    if WORKSPACE.exists():
        ws = json.loads(WORKSPACE.read_text())
        hull = np.array(ws["hull_xy"], dtype=np.float32).reshape(-1, 1, 2)
        inside = cv2.pointPolygonTest(hull, (float(x), float(y)), True)  # metres, + = inside
        if inside < cfg["workspace_inner_margin"]:
            return False
        return z is None or ws["z"][0] <= z <= ws["z"][1]
    hx, hy, hz = home["home_pose"][:3]
    return np.hypot(x - hx, y - hy) <= cfg["max_offset_from_home"] and (z is None or z >= hz - 0.001)


def look(locator, target, img_path, center, out="last_target.jpg", near=None):
    """Find target in the picture. Returns (hit, pixel error = center - object) or (None, None)."""
    print("[look] image:", img_path)
    hit = locator.find(Image.open(img_path).convert("RGB"), target, near=near)
    draw(img_path, hit, out)
    if hit is None:
        print(f"[look] '{target}' not found. See {out}")
        return None, None
    err = center - np.array(hit["center"])
    print(f"[look] found '{hit['vlm_name']}' (score {hit['score']:.2f}) at pixel "
          f"({hit['center'][0]:.0f},{hit['center'][1]:.0f}), {np.linalg.norm(err):.0f} px from center")
    return hit, err


def center_on(bot, locator, target, home, cfg, pose, iters=3, tol=25, ask=True, J=None, near_center=False):
    """Move sideways until target is in the picture center. Returns (pose, hit, img_path) or None.
    J = picture shift per metre of sideways move; defaults to the one measured at home height."""
    J = np.array(home["J_px_per_m"]) if J is None else np.asarray(J)
    center = np.array(home["image_size"]) / 2
    for i in range(iters + 1):
        img = fresh_image()
        # after the first move, stick to the object we are moving towards (nearest the center), even if
        # another one of the same kind scores higher in this picture
        hit, err = look(locator, target, img, center, near=center if (near_center or i > 0) else None)
        if hit is None:
            return None
        if np.linalg.norm(err) <= tol:
            print("[center] centered at", fmt(bot.tcp_pose()))
            return pose, hit, img
        if i == iters:
            print(f"[center] still {np.linalg.norm(err):.0f} px off after {iters} moves -- using it anyway.")
            return pose, hit, img
        d = np.linalg.solve(J, err)  # metres in base x, y that bring the object to the center
        new = list(pose)
        new[0] += d[0]
        new[1] += d[1]
        print(f"[center] move x {d[0] * 100:+.1f} cm, y {d[1] * 100:+.1f} cm -> {fmt(new)}")
        if not allowed(cfg, home, new[0], new[1], new[2]):
            print("[center] that is outside the workspace / max_offset_from_home -- not moving.")
            return None
        if ask:
            if input(f"move there (then auto-correct) at {cfg['speed']} m/s? [y/N] ").lower() != "y":
                return None
            ask = False
        bot.move_linear(new, cfg["speed"], cfg["accel"])
        pose = new
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", help='what to go to, e.g. "water bottle"')
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tol", type=float, default=15)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()

    cfg = load_config()
    home = load_home()
    locator = ObjectLocator()

    if args.dry_run:
        center = np.array(home["image_size"]) / 2
        hit, err = look(locator, args.target, newest_image(after=0), center)
        if hit is not None:
            d = np.linalg.solve(np.array(home["J_px_per_m"]), err)
            print(f"[go_to] would move x {d[0] * 100:+.1f} cm, y {d[1] * 100:+.1f} cm from where the picture was taken")
            print("[go_to] dry run: not moving. See last_target.jpg")
        return

    bot = Robot(cfg["robot_ip"])
    try:
        print("[go_to] home:", fmt(home["home_pose"]))
        if input("move to home? [y/N] ").lower() != "y":
            return
        bot.move_joints(home["home_joints"], cfg["joint_speed"], cfg["joint_accel"])
        center_on(bot, locator, args.target, home, cfg, list(home["home_pose"]), args.iters, args.tol)
    finally:
        bot.close()


if __name__ == "__main__":
    main()
