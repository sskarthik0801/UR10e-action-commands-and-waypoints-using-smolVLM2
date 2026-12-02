"""Command the arm to hover over an object:   python go_to.py "orange bottle"

  1. move to the observation pose (from calibration.json)
  2. take a fresh IV3 picture, find the object (Grounding DINO + SmolVLM2 double check)
  3. pixel -> robot x, y with the calibration homography
  4. show the plan and ASK before moving
  5. move across at the current height, then straight down to `hover_height` above the table

Options:
  --dry-run     do everything except connect to / move the robot (uses the newest image)
  --hover 0.15  override hover height (m above the table)

run_camera.py must be running so pictures arrive (python run_camera.py --receive-only).
"""
import argparse
import json
import time

import cv2
import numpy as np
from PIL import Image

from calibrate import CALIB, newest_image
from locate import ObjectLocator, draw
from robot import Robot, fmt, load_config


def pixel_to_xy(H, u, v):
    return cv2.perspectiveTransform(np.array([[[u, v]]], dtype=np.float64), np.array(H)).ravel()


def inside_workspace(calib, x, y, margin):
    xs, ys = zip(*[p[:2] for p in calib["marks_xyz"]])
    return min(xs) - margin <= x <= max(xs) + margin and min(ys) - margin <= y <= max(ys) + margin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", help='what to go to, e.g. "orange bottle"')
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--hover", type=float)
    args = p.parse_args()

    cfg = load_config()
    calib = json.loads(CALIB.read_text())
    hover = args.hover if args.hover is not None else cfg["hover_height"]
    locator = ObjectLocator()

    bot = None
    if args.dry_run:
        img_path = newest_image(after=0)
    else:
        bot = Robot(cfg["robot_ip"])
        print("[go_to] observation pose:", fmt(calib["obs_pose"]))
        if input("move to the observation pose? [y/N] ").lower() != "y":
            return bot.close()
        bot.move_joints(calib["obs_joints"], cfg["joint_speed"], cfg["joint_accel"])
        img_path = newest_image(after=time.time() + 1.0)  # first image taken after the arm settled

    print("[go_to] image:", img_path)
    image = Image.open(img_path).convert("RGB")
    hit = locator.find(image, args.target)
    draw(img_path, hit, "last_target.jpg")
    if hit is None:
        print(f"[go_to] '{args.target}' not found -- not moving. See last_target.jpg")
        return bot and bot.close()

    u, v = hit["center"]
    x, y = pixel_to_xy(calib["homography"], u, v)
    z = calib["table_z"] + hover
    rx, ry, rz = calib["obs_pose"][3:]  # keep the tool pointing down, like at the observation pose
    above = [x, y, calib["obs_pose"][2], rx, ry, rz]
    target = [x, y, z, rx, ry, rz]
    print(f"[go_to] found '{hit['vlm_name']}' (score {hit['score']:.2f}) at pixel ({u:.0f},{v:.0f})")
    print("[go_to] target:", fmt(target), f" ({hover:.2f} m above table)  -- see last_target.jpg")

    if not inside_workspace(calib, x, y, cfg["workspace_margin"]):
        print("[go_to] target is OUTSIDE the calibrated area -- not moving.")
        return bot and bot.close()
    if args.dry_run:
        return print("[go_to] dry run: not moving.")

    if input(f"move there at {cfg['speed']} m/s? [y/N] ").lower() != "y":
        return bot.close()
    try:
        bot.move_linear(above, cfg["speed"], cfg["accel"])   # across, at observation height
        bot.move_linear(target, cfg["speed"], cfg["accel"])  # then straight down to hover height
        print("[go_to] arrived:", fmt(bot.tcp_pose()))
    finally:
        bot.close()


if __name__ == "__main__":
    main()
