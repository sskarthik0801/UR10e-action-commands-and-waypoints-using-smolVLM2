"""Define the space the arm may use by MOVING IT BY HAND. Never moves the robot itself.

    python workspace.py          # records the arm while you hand-guide it; press Enter to finish
    python workspace.py --show   # print the saved space
    python workspace.py --add    # KEEP the saved space and add what you sweep now (e.g. go lower)

How to record:
  1. On the pendant, use Freedrive (hold the freedrive button on the back of the pendant; on some
     setups you must switch to Local mode for it -- recording works in Local or Remote).
  2. Run this script, then sweep the arm around the WHOLE space it may use: the outer edges, and
     the LOWEST height it may go to anywhere. Include the tilted side-view positions around the
     area where objects will be (about 30-40 cm above the table, off to the sides).
  3. Press Enter.

Saves workspace.json: the outline (convex hull) of everywhere the TCP went, in robot base x/y,
plus the lowest and highest TCP height. go_to.py / measure.py refuse any move whose target is
outside it (or closer than `workspace_inner_margin` to its edge).

NOTE: only the TCP point is checked. The camera sticks out from it -- sweep with some room to spare.
"""
import argparse
import json
import threading
import time

import cv2
import numpy as np

from go_to import WORKSPACE
from robot import Robot, load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--show", action="store_true")
    p.add_argument("--add", action="store_true", help="merge with the saved workspace instead of replacing it")
    args = p.parse_args()
    if args.show:
        return print(WORKSPACE.read_text() if WORKSPACE.exists() else "no workspace.json yet")

    cfg = load_config()
    bot = Robot(cfg["robot_ip"], control=False)
    points, done = [], threading.Event()

    def record():
        while not done.is_set():
            points.append(bot.tcp_pose()[:3])
            time.sleep(0.05)

    input("Put the arm in freedrive, then press Enter to START recording ... ")
    t = threading.Thread(target=record, daemon=True)
    t.start()
    print("recording -- move the arm around the whole allowed space (edges AND lowest height).")
    while True:
        input("press Enter to STOP ... ")
        pts = np.array(points)
        span = pts.max(0) - pts.min(0)
        if min(span[:2]) < 0.05 and not args.add:
            print(f"   only {span[0] * 100:.0f} x {span[1] * 100:.0f} cm covered so far -- keep moving, then Enter")
            continue
        break
    done.set()
    t.join()
    bot.close()

    pts = np.array(points)
    if args.add and WORKSPACE.exists():
        old = json.loads(WORKSPACE.read_text())
        print(f"   merging with the saved workspace (lowest TCP z was {old['z'][0]:.3f}, now {min(old['z'][0], pts[:, 2].min()):.3f})")
        old_pts = [[x, y, z] for x, y in old["hull_xy"] for z in old["z"]]
        pts = np.vstack([pts, np.array(old_pts)])
        span = pts.max(0) - pts.min(0)
    hull = cv2.convexHull(pts[:, :2].astype(np.float32)).reshape(-1, 2)
    ws = {"hull_xy": hull.tolist(), "z": [float(pts[:, 2].min()), float(pts[:, 2].max())],
          "x": [float(pts[:, 0].min()), float(pts[:, 0].max())],
          "y": [float(pts[:, 1].min()), float(pts[:, 1].max())], "samples": len(pts)}
    if WORKSPACE.exists():  # keep the previous one, in case this recording was a mistake
        WORKSPACE.with_suffix(".json.bak").write_text(WORKSPACE.read_text())
        print(f"   (previous workspace saved as {WORKSPACE.with_suffix('.json.bak').name} -- "
              "copy it back over workspace.json to undo)")
    WORKSPACE.write_text(json.dumps(ws, indent=2))
    print(f"saved {WORKSPACE}: {len(pts)} samples, outline with {len(hull)} corners, "
          f"{span[0] * 100:.0f} x {span[1] * 100:.0f} cm, TCP height {ws['z'][0]:.3f}..{ws['z'][1]:.3f} m")


if __name__ == "__main__":
    main()
