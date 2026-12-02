"""Teach the system how camera pixels map to robot X/Y on the table. Never moves the robot.

How it works: the camera is on the arm, so we always take pictures from ONE fixed
"observation pose". From that pose, the flat table is a fixed picture, and a 3x3
homography turns any pixel (u, v) into a table position (x, y) in the robot base frame.

Steps (the script walks you through them):
  1. Put 4-6 small marks (stickers / pen crosses) on the table, spread over the camera's view.
  2. Jog the arm (pendant or freedrive) so the camera looks straight down at them. Press Enter:
     the joint angles are saved as the observation pose.
  3. A picture opens. Click each mark in order, then press any key.
  4. For each mark: jog the tool tip to just touch it, press Enter. The robot's x, y, z is read.
  5. Saves calibration.json and prints the error in mm.

    python calibrate.py

run_camera.py must be running so pictures arrive (python run_camera.py --receive-only).
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from robot import Robot, fmt, load_config

HERE = Path(__file__).parent
CALIB = HERE / "calibration.json"
INCOMING = HERE / "incoming"


def newest_image(after=0.0, timeout=10.0):
    """Path of the newest camera image saved after time `after` (waits for one to arrive)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        # stat each file once; run_camera.py deletes old images at any moment, so skip ones that vanish
        stamped = []
        for f in INCOMING.rglob("*"):
            if f.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}:
                try:
                    st = f.stat()
                except FileNotFoundError:
                    continue
                if st.st_mtime > after:
                    stamped.append((st.st_mtime, st.st_size, f))
        if stamped:
            _, size, newest = max(stamped, key=lambda t: t[0])
            time.sleep(0.15)  # the IV3 may still be uploading it: wait until the size stops changing
            try:
                if newest.stat().st_size == size:
                    return newest
            except FileNotFoundError:
                pass
            continue
        time.sleep(0.2)
    raise TimeoutError("no new camera image -- is run_camera.py running and the IV3 in Run mode?")


def click_points(image_path):
    img = cv2.imread(str(image_path))
    points = []

    def on_click(event, u, v, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((u, v))
            cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
            cv2.putText(img, str(len(points)), (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow(win, img)

    win = "click each mark in order, then press any key"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    cv2.imshow(win, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return points


def main():
    cfg = load_config()
    bot = Robot(cfg["robot_ip"], control=False)  # read only: this script never moves the arm

    input("\n1) Place 4-6 marks on the table.\n"
          "2) Jog the arm so the camera looks straight down at all of them.\n"
          "   Press Enter when it's in place ... ")
    obs_q, obs_pose = bot.joints(), bot.tcp_pose()
    print("   observation pose:", fmt(obs_pose))

    print("   waiting for a fresh camera image ...")
    img_path = newest_image(after=time.time() + 1.0)  # +1 s: skip images taken while the arm was still moving
    print("   using", img_path)
    pixels = click_points(img_path)
    if len(pixels) < 4:
        raise SystemExit(f"need at least 4 marks, you clicked {len(pixels)}")

    print("\n3) Now touch each mark with the TOOL TIP (the TCP set on the pendant).")
    robot_xyz = []
    for i, (u, v) in enumerate(pixels, 1):
        input(f"   jog the tip onto mark {i} (pixel {u},{v}), then press Enter ... ")
        x, y, z = bot.tcp_pose()[:3]
        robot_xyz.append((x, y, z))
        print(f"   mark {i}: x={x:.4f} y={y:.4f} z={z:.4f}")
    bot.close()

    px = np.array(pixels, dtype=np.float64)
    xy = np.array([p[:2] for p in robot_xyz], dtype=np.float64)
    H, _ = cv2.findHomography(px, xy)
    pred = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors_mm = np.linalg.norm(pred - xy, axis=1) * 1000

    CALIB.write_text(json.dumps({
        "obs_joints": obs_q,
        "obs_pose": obs_pose,
        "homography": H.tolist(),
        "table_z": float(np.mean([p[2] for p in robot_xyz])),
        "marks_pixels": pixels,
        "marks_xyz": robot_xyz,
        "image": str(img_path),
    }, indent=2))
    print(f"\nsaved {CALIB}")
    print("error per mark (mm):", np.round(errors_mm, 1), f" mean {errors_mm.mean():.1f} mm")
    if len(pixels) == 4:
        print("(with exactly 4 marks the error is always ~0 -- use 5-6 marks to get a real accuracy check)")
    elif errors_mm.max() > 10:
        print("WARNING: >10 mm error. Re-click carefully, or check the tool TCP setting on the pendant.")


if __name__ == "__main__":
    main()
