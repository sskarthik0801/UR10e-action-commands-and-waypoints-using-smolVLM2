"""Find an object, measure it from the TOP and the SIDE, estimate weight, send a grip to a dummy gripper.

    python measure.py "water bottle" --material metal
    python measure.py "bottle" --tilt 50       # side-view tilt from vertical, degrees (default 55)
    python measure.py "bottle" --dry-run       # newest picture only: top footprint, no motion

Steps (all moves checked against workspace.json -- record it first with workspace.py):
  1. SEARCH   from home, then a grid of top-down viewpoints over the workspace
  2. CENTER   exactly over the object (top view)
  2b DOWN     straight down until the object fills ~half the picture (top_fill), never closer than
              measure_distance_m (config, 0.35) to the table
              (never below the lowest height recorded in workspace.json), then re-center
  3. TOP      cut the object out -> length, width (mm) and which way its long axis points
  4. SIDE     tilt the camera (in 3 steps) around the object so it looks ACROSS the long axis,
              re-center it in the tilted picture, cut it out again:
                 length in the side picture  = known length from the top  -> mm-per-pixel ruler
                 vertical size in the picture = height*sin(tilt) + width*cos(tilt)
                 -> height = (vertical - width*cos(tilt)) / sin(tilt)
  5. GRIP     size + material -> worst-case weight -> force / pressure / torque
  6. APPROACH STRAIGHT from the side view to approach_clearance_m (0.08) above the object's top -- no
              pictures (too close to see), no questions -- dummy grip, release, straight up to home height.
              (If the side view didn't fit: from the top view instead; if the height is unknown: no approach.)

Needs home.py fully calibrated (incl. depth step) and run_camera.py --receive-only running.
Results: measure_result.json, measure_top.jpg, measure_side.jpg, gripper_log.jsonl
"""
import argparse
import json
import math
import time

import cv2
import numpy as np
from PIL import Image

from calibrate import newest_image
from go_to import WORKSPACE, allowed, center_on, load_home, look
from gripper import DummyGripper, plan_grip
from home import fresh_image, image_shift
from locate import ObjectLocator
from robot import Robot, fmt, load_config

NUDGE = 0.02  # m, to learn how the tilted picture moves


# ---------- small geometry helpers ----------
def rotvec_to_R(r):
    return cv2.Rodrigues(np.array(r, dtype=np.float64))[0]


def R_to_rotvec(R):
    return cv2.Rodrigues(R)[0].ravel().tolist()


def rotate_pose_about(pose, pivot, axis, angle):
    """Rotate a TCP pose rigidly about a line through `pivot` along `axis` (base frame) by `angle` rad."""
    Rt = rotvec_to_R(np.asarray(axis) / np.linalg.norm(axis) * angle)
    pos = np.asarray(pivot) + Rt @ (np.asarray(pose[:3]) - pivot)
    return pos.tolist() + R_to_rotvec(Rt @ rotvec_to_R(pose[3:]))


def pose_ok(cfg, home, pose):
    return allowed(cfg, home, pose[0], pose[1], pose[2])


# ---------- cut-out ----------
def silhouette(img_path, box):
    """GrabCut the object inside `box`. Returns the object's pixel coordinates (N x 2) or None."""
    img = cv2.imread(str(img_path))
    x1, y1, x2, y2 = [int(v) for v in box]
    pad = 40
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
    crop = img[cy1:cy2, cx1:cx2]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.grabCut(crop, mask, (x1 - cx1, y1 - cy1, x2 - x1, y2 - y1),
                np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[biggest, cv2.CC_STAT_AREA] < 0.3 * (x2 - x1) * (y2 - y1):
        return None
    ys, xs = np.nonzero(labels == biggest)
    return np.column_stack([xs + cx1, ys + cy1]).astype(np.float64)


def extent(points, direction):
    """Size of the point cloud along a unit direction (1st..99th percentile, ignores stray pixels)."""
    proj = points @ direction
    lo, hi = np.percentile(proj, [1, 99])
    return hi - lo, lo, hi


# ---------- 3. top view ----------
def top_view(img_path, box, J):
    """Length/width (mm) of the footprint and the long axis direction in the robot base frame."""
    pts = silhouette(img_path, box)
    if pts is None:
        x1, y1, x2, y2 = box
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        method = "box (cut-out failed)"
    else:
        method = "cut-out"
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    long_img = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    if h > w:
        long_img = np.array([-long_img[1], long_img[0]])
    J = np.asarray(J)
    long_base = np.linalg.solve(J, long_img)
    long_base /= np.linalg.norm(long_base)
    px_per_m = np.linalg.norm(J, axis=0).mean()  # scale at TABLE level at this height (object top is closer -> slight overestimate)
    return {"length_mm": max(w, h) / px_per_m * 1000, "width_mm": min(w, h) / px_per_m * 1000,
            "long_axis_base": long_base.tolist(),
            "long_axis_deg": math.degrees(math.atan2(long_base[1], long_base[0])),
            "rect": ((cx, cy), (w, h), ang), "method": method}


# ---------- 4. side view ----------
ROUND_WORDS = {"bottle", "can", "cylinder", "tube", "jar", "flask", "thermos", "tumbler", "pipe", "rod",
               "pen", "marker", "pencil", "roll", "spray", "battery", "glass", "cup", "mug"}


def is_round_lying(top, *names):
    """Long footprint AND a round kind of thing -> lying with a round cross-section."""
    from locate import content_words
    words = set().union(*(content_words(n) for n in names if n))
    return top["length_mm"] > 1.4 * top["width_mm"] and bool(words & ROUND_WORDS)


def plan_side_view(pose, home, cfg, long_axis, tilt_deg, dist, length_mm):
    """Orbit the camera around the object, in 3 steps, across its long axis.
    Tries the requested tilt first, then smaller tilts (down to 30 deg) and shorter distances (moving
    straight down first) until every step fits the workspace -- while the whole object still fits in
    the picture. Returns (steps, axis, tilt_deg, radius) or (None, None, None, None)."""
    table_z = pose[2] - dist  # assumes the camera lens is near the TCP; re-centering fixes the rest
    pivot = np.array([pose[0], pose[1], table_z + 0.03])
    axis = np.array([long_axis[0], long_axis[1], 0.0])
    W = home["image_size"][0]
    r_min = max(cfg["measure_distance_m"], length_mm / 1000 * home["focal_px"] / (0.8 * W))  # object <= 80 % of width
    radii = [float(r) for r in np.arange(dist, r_min, -0.05)] + [r_min] if dist > r_min else [dist]
    for tilt in range(int(tilt_deg), 29, -5):
        for r in radii:
            start = list(pose)
            start[2] -= dist - r  # straight down to the orbit radius first (if shorter)
            for sign in (1, -1):
                steps = [rotate_pose_about(start, pivot, axis, sign * math.radians(tilt) * k / 3) for k in (1, 2, 3)]
                if r < dist:
                    steps = [start] + steps
                if all(pose_ok(cfg, home, s) for s in steps):
                    if tilt != int(tilt_deg) or r != dist:
                        print(f"[side] {tilt_deg:.0f} deg doesn't fit the workspace -> using {tilt} deg at {r * 100:.0f} cm")
                    return steps, axis, tilt, r
    return None, None, None, None


def tilted_image_axes(home, side_pose, r, dirs):
    """Picture shift (px) per metre of camera move along each base direction in `dirs`, at the tilted pose,
    for things `r` metres away. Computed, not measured (no nudge moves near the workspace edge):
      at home, J maps base x/y moves to pixels. Re-express that per TOOL x/y move (K), then at any pose a base
      move d is the tool move R^T d, and everything scales with 1/distance."""
    Rh = rotvec_to_R(home["home_pose"][3:])
    K = np.array(home["J_px_per_m"]) @ np.linalg.inv(Rh.T[:2, :2])
    Rs = rotvec_to_R(side_pose[3:])
    scale = home["table_depth_m"] / r
    return np.column_stack([scale * K @ (Rs.T @ np.asarray(e))[:2] for e in dirs])


def side_view(bot, locator, target, home, cfg, pose, top, tilt_deg, dist, shape="auto", iters=2, tol=40, stay=False):
    """Tilt, re-center, cut out -> (height m or None, side picture, path).
    Returns to the starting top pose -- except with stay=True after a GOOD measurement: then the arm stays
    at the side view and `path` (top pose ... side pose) is returned so the caller can still retrace it."""
    steps, axis, _, r = plan_side_view(pose, home, cfg, top["long_axis_base"], tilt_deg, dist, top["length_mm"])
    if steps is None:
        print("[side] no side view (even 30 deg) fits the workspace -- record a wider/lower workspace.")
        return None, None, None
    path = [pose]
    ok = False
    try:
        for s in steps:
            print("[side] tilting ->", fmt(s))
            bot.move_linear(s, cfg["speed"], cfg["accel"])
            path.append(s)
        side = steps[-1]
        R = rotvec_to_R(side[3:])
        view = R @ [0, 0, 1]                          # tool z = where the camera looks
        a = axis / np.linalg.norm(axis)               # long axis: horizontal, across the picture
        b = np.cross(view, a)
        b /= np.linalg.norm(b)                        # the other in-picture direction
        Jt = tilted_image_axes(home, side, r, (a, b))
        center = np.array(home["image_size"]) / 2
        for i in range(iters + 1):
            img = fresh_image()
            hit, err = look(locator, target, img, center, out="measure_side.jpg", near=center)
            if hit is None:
                return None, None, None
            if np.linalg.norm(err) <= tol or i == iters:
                break
            d = np.linalg.solve(Jt, err)
            new = list(side)
            for j in range(3):
                new[j] += d[0] * a[j] + d[1] * b[j]
            if not pose_ok(cfg, home, new):
                print("[side] re-centering would leave the workspace -- measuring from here")
                break
            bot.move_linear(new, cfg["speed"], cfg["accel"])
            side = new
            path.append(new)

        pts = silhouette(img, hit["box"])
        if pts is None:
            print("[side] could not cut the object out of the side picture")
            return None, img, None
        u = Jt[:, 0] / np.linalg.norm(Jt[:, 0])       # long axis direction in the picture
        v = np.array([-u[1], u[0]])                    # perpendicular: "up" in the picture
        L_px, _, _ = extent(pts, u)
        V_px, v_lo, v_hi = extent(pts, v)
        mm_per_px = top["length_mm"] / L_px
        V_mm = V_px * mm_per_px
        t = math.acos(min(1.0, -view[2]))  # the REAL tilt of the camera from vertical (home may not be exactly vertical)
        tilt_deg = math.degrees(t)
        # What the picture's vertical size V means depends on the object's cross-section (seen end-on):
        #   rectangle W x H (box, or a bottle STANDING up):  V = W*cos(t) + H*sin(t)  -> solve for H
        #   circle of diameter D (bottle/can LYING down):    V = D at every tilt      -> H = V
        if shape == "auto":
            shape = "round" if is_round_lying(top, target, hit["vlm_name"]) else "box"
        if shape == "round":
            height_mm = V_mm
            how = f"round, lying -> height = vertical size (top-view width was {top['width_mm']:.0f} mm)"
        else:
            height_mm = (V_mm - top["width_mm"] * math.cos(t)) / math.sin(t)
            how = f"box/standing -> ({V_mm:.0f} - {top['width_mm']:.0f}*cos {tilt_deg:.0f}) / sin {tilt_deg:.0f}"
        print(f"[side] cross-section {how}")
        print(f"[side] length {L_px:.0f} px = {top['length_mm']:.0f} mm -> {mm_per_px:.3f} mm/px; "
              f"vertical {V_px:.0f} px = {V_mm:.0f} mm -> height {height_mm:.0f} mm")
        drawing = cv2.imread(str(img))
        for p in pts[::25]:
            drawing[int(p[1]), int(p[0])] = (0, 255, 0)
        c = pts.mean(0)
        for vec, length, col in ((u, L_px, (255, 0, 0)), (v, V_px, (0, 0, 255))):
            p1, p2 = (c - vec * length / 2).astype(int), (c + vec * length / 2).astype(int)
            cv2.line(drawing, tuple(map(int, p1)), tuple(map(int, p2)), col, 3)
        cv2.putText(drawing, f"height ~{height_mm:.0f} mm (tilt {tilt_deg:.0f} deg)", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
        cv2.imwrite("measure_side.jpg", drawing)
        ok = height_mm > 0
        return (height_mm / 1000 if ok else None), img, (path if stay and ok else None)
    finally:
        if not (stay and ok):
            print("[side] going back to the top view ...")
            for p in reversed(path[:-1]):  # retrace the same path backwards
                bot.move_linear(p, cfg["speed"], cfg["accel"])


# ---------- go down ----------
def go_down(bot, home, cfg, above, hit):
    """Straight down from `above` until the object fills ~top_fill of the picture width -- but never
    closer than measure_distance_m, and never below the recorded workspace.
    Returns (low pose, J at that height, camera-to-table distance)."""
    Z = home["table_depth_m"]
    J = np.array(home["J_px_per_m"])
    x1, y1, x2, y2 = hit["box"]
    long_px = max(x2 - x1, y2 - y1)  # object size in the picture at THIS height
    target = Z * long_px / (cfg["top_fill"] * home["image_size"][0])  # size grows by Z/target going down
    target = min(Z, max(target, cfg["measure_distance_m"]))
    if WORKSPACE.exists():
        z_floor = json.loads(WORKSPACE.read_text())["z"][0]
        target = max(target, Z - (above[2] - z_floor))  # lowest allowed TCP height -> closest allowed distance
    if target >= Z - 0.01:
        print("[down] workspace doesn't allow going lower -- measuring from here")
        return above, J, Z
    low = list(above)
    low[2] -= Z - target
    print(f"[down] {(Z - target) * 100:.0f} cm down -> camera ~{target * 100:.0f} cm above the table: {fmt(low)}")
    bot.move_linear(low, cfg["speed"], cfg["accel"])
    return low, J * Z / target, target  # closer -> everything looks bigger by Z/target


# ---------- search ----------
def viewpoints(home):
    hx, hy = home["home_pose"][:2]
    points = [(hx, hy)]
    if not WORKSPACE.exists():
        return points
    ws = json.loads(WORKSPACE.read_text())
    Jinv = np.linalg.inv(np.array(home["J_px_per_m"]))
    W, H = home["image_size"]
    corners = np.array([Jinv @ [sx * W / 2, sy * H / 2] for sx in (-1, 1) for sy in (-1, 1)])
    step = 0.6 * (corners.max(0) - corners.min(0))
    axes = []
    for k, (lo, hi) in enumerate((ws["x"], ws["y"])):
        n = max(1, math.ceil((hi - lo) / step[k]))
        axes.append([lo + (hi - lo) * (i + 0.5) / n for i in range(n)])
    for j, y in enumerate(axes[1]):
        for x in (axes[0] if j % 2 == 0 else axes[0][::-1]):
            points.append((x, y))
    return points


def search(bot, locator, target, home, cfg):
    center = np.array(home["image_size"]) / 2
    for i, (x, y) in enumerate(viewpoints(home)):
        pose = list(home["home_pose"])
        pose[0], pose[1] = x, y
        if not pose_ok(cfg, home, pose):
            continue
        print(f"[search] viewpoint {i + 1}: x={x:.3f} y={y:.3f}")
        bot.move_linear(pose, cfg["speed"], cfg["accel"])
        img = fresh_image()
        hit, _ = look(locator, target, img, center)
        if hit is not None:
            return pose, hit, img
    return None


# ---------- report + grip ----------
def save_top_picture(img_path, top, out="measure_top.jpg"):
    img = cv2.imread(str(img_path))
    cv2.drawContours(img, [cv2.boxPoints(top["rect"]).astype(int)], 0, (0, 255, 0), 3)
    cv2.putText(img, f"{top['length_mm']:.0f} x {top['width_mm']:.0f} mm", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imwrite(out, img)


def report(target, hit, top, height_m, height_src, material, cfg, tilt, pose=None):
    dims = {"length_mm": round(top["length_mm"], 1), "width_mm": round(top["width_mm"], 1),
            "height_mm": round(height_m * 1000, 1) if height_m else None}
    plan = plan_grip(dims["length_mm"], dims["width_mm"], dims["height_mm"] or dims["width_mm"],
                     material, cfg.get("gripper"))
    if dims["height_mm"] is None:
        plan["warnings"].append("height unknown -- assumed equal to the width for the weight estimate")
    result = {"target": target, "vlm_name": hit["vlm_name"], "score": hit["score"], "dimensions": dims,
              "long_axis_deg_in_base": round(top["long_axis_deg"], 1), "side_tilt_deg": tilt,
              "height_from": height_src, "top_method": top["method"], "grip": plan, "tcp_pose_over_object": pose}
    with open("measure_result.json", "w") as f:
        json.dump(result, f, indent=2)

    h = f"{dims['height_mm']:.0f} mm" if dims["height_mm"] else "unknown"
    print(f"\n=== {hit['vlm_name']} ===")
    print(f"  size    : {dims['length_mm']:.0f} long x {dims['width_mm']:.0f} wide x {h} high  (height from {height_src})")
    print(f"  lies at : {top['long_axis_deg']:.0f} deg in the robot base frame")
    print(f"  weight  : up to {plan['worst_case_mass_kg']} kg (if full of liquid; {plan['est_volume_l']} L, {material})")
    print(f"  grip    : open {plan['open_width_mm']} mm -> close to {plan['close_width_mm']} mm, "
          f"force {plan['force_n']} N, pad pressure {plan['pressure_kpa']} kPa, motor torque {plan['motor_torque_nm']} N*m")
    for w in plan["warnings"]:
        print("  WARNING:", w)
    return plan


def approach_pose(home, cfg, top_pose, dist, height_m):
    """Camera straight above the object, approach_clearance_m above its TOP (clipped to the workspace floor).
    `top_pose` = the centered top view, `dist` = its camera-to-table distance. None if not allowed."""
    near = list(top_pose)
    near[2] -= dist - height_m - cfg["approach_clearance_m"]
    if WORKSPACE.exists():
        floor = json.loads(WORKSPACE.read_text())["z"][0]
        if near[2] < floor:
            print(f"[approach] workspace floor stops it {(floor - near[2]) * 100:.0f} cm higher than planned")
            near[2] = floor + 0.001
    return near if pose_ok(cfg, home, near) else None


def approach(bot, cfg, near, gap_m, plan, grip_angle, up_z):
    """Blind (too close to see): from where the arm is now -- the side view -- straight to `near`,
    dummy grip, release, then straight UP to height up_z. No questions.
    The path never dips below `near`'s height: if the arm is lower, it first rises in place.
    (Both ends are inside the convex workspace, so the straight line between them is too.)"""
    cur = bot.tcp_pose()
    if cur[2] < near[2]:
        bot.move_linear(cur[:2] + [near[2]] + cur[3:], cfg["approach_speed"], cfg["accel"])
    print(f"[approach] straight to the object -> camera ~{gap_m * 100:.0f} cm above its top (blind: no pictures)")
    try:
        bot.move_linear(near, cfg["approach_speed"], cfg["accel"])
        g = DummyGripper()
        g.open(plan["open_width_mm"])
        g.grip(plan, grip_angle)
        time.sleep(1.0)
        g.send({"cmd": "release", "width_mm": plan["open_width_mm"]})
    finally:
        print("[approach] straight up ...")
        bot.move_linear(near[:2] + [up_z] + near[3:], cfg["speed"], cfg["accel"])


def measure_object(bot, locator, home, cfg, target, material="unknown", tilt=55, shape="auto", confirm=True):
    """Search -> center -> down -> top view -> side view (height) -> STRAIGHT from the side view to the
    object (dummy grip) -> straight up. One y/N at the start. Returns the report dict or None."""
    print(f"[measure] search -> center -> go down -> top view -> side view ({tilt:.0f} deg) -> straight to the object"
          f" -> up.\n          Only inside workspace.json. Hand near the e-stop.")
    if confirm and input("start? [y/N] ").lower() != "y":
        return None
    bot.move_joints(home["home_joints"], cfg["joint_speed"], cfg["joint_accel"])
    found = search(bot, locator, target, home, cfg)
    if found is None:
        print(f"[measure] '{target}' not found anywhere in the workspace.")
        return None
    found = center_on(bot, locator, target, home, cfg, found[0], ask=False)
    if found is None:
        return None
    above, hit, img = found
    low, J_low, dist = go_down(bot, home, cfg, above, hit)
    pose = low
    if low != above:
        found = center_on(bot, locator, target, home, cfg, low, ask=False, J=J_low, near_center=True)
        if found is None:
            bot.move_linear(above, cfg["speed"], cfg["accel"])
            return None
        pose, hit, img = found
    top = top_view(img, hit["box"], J_low)
    save_top_picture(img, top)
    print(f"[top] {top['length_mm']:.0f} x {top['width_mm']:.0f} mm, long axis {top['long_axis_deg']:.0f} deg")

    path = None
    try:
        height, _, path = side_view(bot, locator, target, home, cfg, pose, top, tilt, dist, shape, stay=True)
        src = "side view"
    except RuntimeError as e:
        print(f"[side] side view failed ({e})")
        height = None
    at = np.array(bot.tcp_pose()[:3])
    expected = path[-1] if path else pose  # stayed at the side view, or retraced to the top view
    if np.linalg.norm(at - expected[:3]) > 0.01:
        raise SystemExit("[measure] arm is not where it should be -- stopping. Check the pendant.")
    if height is None:
        if is_round_lying(top, target, hit["vlm_name"]):
            height, src = top["width_mm"] / 1000, "top-view width (lying round object)"
        else:
            src = "unknown"
    plan = report(target, hit, top, height, src, material, cfg, tilt, pose)

    near = approach_pose(home, cfg, pose, dist, height) if height else None
    if near is None:
        print("[approach] " + ("height unknown -- not approaching blind." if not height
                               else "the spot above the object is outside the workspace -- skipped."))
        if path:  # still at the side view: go back the way we came
            for p in reversed(path[:-1]):
                bot.move_linear(p, cfg["speed"], cfg["accel"])
        bot.move_linear(pose[:2] + [above[2]] + pose[3:], cfg["speed"], cfg["accel"])
    else:
        gap = dist - height - (pose[2] - near[2])
        approach(bot, cfg, near, gap, plan, top["long_axis_deg"] + 90, up_z=above[2])
    print("[measure] done:", fmt(bot.tcp_pose()), " -- see measure_top.jpg, measure_side.jpg")
    return json.loads(open("measure_result.json").read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", help='e.g. "water bottle"')
    p.add_argument("--material", default="unknown", choices=["plastic", "metal", "glass", "unknown"])
    p.add_argument("--tilt", type=float, default=55, help="side view tilt from vertical, degrees (30-70)")
    p.add_argument("--shape", default="auto", choices=["auto", "round", "box"],
                   help="cross-section: round = lying bottle/can, box = box or standing object (auto: from top view)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 30 <= args.tilt <= 70:
        raise SystemExit("--tilt must be between 30 and 70 degrees")

    cfg = load_config()
    home = load_home()
    if "table_depth_m" not in home:
        raise SystemExit("no depth calibration yet -- run: python home.py --depth-only")
    locator = ObjectLocator()
    center = np.array(home["image_size"]) / 2

    if args.dry_run:
        img = newest_image(after=0)
        hit, _ = look(locator, args.target, img, center)
        if hit is None:
            return
        top = top_view(img, hit["box"], home["J_px_per_m"])
        save_top_picture(img, top)
        h, src = (top["width_mm"] / 1000, "top-view width (lying round object)") \
            if top["length_mm"] > 1.4 * top["width_mm"] else (None, "unknown")
        plan = report(args.target, hit, top, h, src, args.material, cfg, args.tilt)
        g = DummyGripper()
        g.open(plan["open_width_mm"])
        g.grip(plan, top["long_axis_deg"] + 90)
        print("\n[measure] dry run: top view only, nothing moved. See measure_top.jpg")
        return

    if not WORKSPACE.exists():
        raise SystemExit("record the allowed space first: python workspace.py (the side view moves far from home)")
    bot = Robot(cfg["robot_ip"])
    try:
        measure_object(bot, locator, home, cfg, args.target, args.material, args.tilt, args.shape)
    finally:
        bot.close()

if __name__ == "__main__":
    main()
