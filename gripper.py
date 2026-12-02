"""Grip planning + a DUMMY gripper that only logs commands (no hardware).

plan_grip(): from object size + material -> open width, close width, force (N), pad pressure (kPa),
motor torque (N*m). Swap DummyGripper for a real driver later; it only needs .send(cmd).

The camera can't weigh things, so the mass is a WORST CASE: the object's volume full of water
plus a container weight. The force is then capped so a plastic bottle isn't crushed.
"""
import json
import math
import time
from pathlib import Path

LOG = Path(__file__).parent / "gripper_log.jsonl"

# Assumed gripper: two parallel fingers with rubber pads, driven by a motor + pinion/lead screw.
# Put your real gripper's numbers in config.json under "gripper" to override these.
GRIPPER_DEFAULTS = {
    "max_open_mm": 110,       # widest opening
    "pad_area_mm2": 20 * 30,  # contact area of ONE finger pad
    "pinion_radius_mm": 10,   # motor torque -> finger force conversion
    "efficiency": 0.7,        # gearbox/transmission losses
    "max_force_n": 140,       # gripper's own limit
    "safety_factor": 2.0,
    "lift_accel": 2.0,        # m/s^2 extra on top of gravity while lifting
    "clearance_mm": 15,       # open this much wider than the object before closing
    "squeeze_mm": 5,          # close this much NARROWER than the object (the force limit stops the fingers)
}

# friction of rubber pads on the material, crush-safe max squeeze force, empty-container mass per litre
MATERIALS = {
    "plastic": {"mu": 0.5, "max_force_n": 25, "shell_kg_per_l": 0.03},
    "metal":   {"mu": 0.4, "max_force_n": 80, "shell_kg_per_l": 0.25},
    "glass":   {"mu": 0.35, "max_force_n": 60, "shell_kg_per_l": 0.40},
    "unknown": {"mu": 0.35, "max_force_n": 25, "shell_kg_per_l": 0.40},  # pessimistic on everything
}


def plan_grip(length_mm, width_mm, height_mm, material="unknown", gripper=None):
    g = dict(GRIPPER_DEFAULTS, **(gripper or {}))
    m = MATERIALS.get(material, MATERIALS["unknown"])

    # volume: cylinder if elongated (bottle/can lying or standing), else box
    if length_mm > 1.4 * width_mm:
        d = (width_mm + height_mm) / 2 if height_mm > 0 else width_mm
        volume_l = math.pi * (d / 2) ** 2 * length_mm / 1e6
        shape = "cylinder"
    else:
        volume_l = length_mm * width_mm * max(height_mm, 1) / 1e6
        shape = "box"
    mass_kg = volume_l * 1.0 + volume_l * m["shell_kg_per_l"]  # full of water + container

    # two-finger friction grip: 2 * mu * F >= m * (g + a) * safety
    need_n = mass_kg * (9.81 + g["lift_accel"]) * g["safety_factor"] / (2 * m["mu"])
    cap_n = min(m["max_force_n"], g["max_force_n"])
    force_n = min(need_n, cap_n)
    warnings = []
    if need_n > cap_n:
        warnings.append(f"needs {need_n:.0f} N if full, but >{cap_n:.0f} N may crush/damage it -- "
                        "grip at the cap and lift slowly, or support it from below")
    if width_mm + g["clearance_mm"] > g["max_open_mm"]:
        warnings.append(f"object ({width_mm:.0f} mm) is too wide for the gripper ({g['max_open_mm']} mm)")

    return {
        "material": material, "shape": shape,
        "grip_across_mm": round(width_mm, 1),
        "open_width_mm": round(min(width_mm + g["clearance_mm"], g["max_open_mm"]), 1),
        "close_width_mm": round(max(width_mm - g["squeeze_mm"], 0), 1),  # a bit inside; force limit stops it
        "est_volume_l": round(volume_l, 3), "worst_case_mass_kg": round(mass_kg, 3),
        "force_n": round(force_n, 1),
        "pressure_kpa": round(force_n / g["pad_area_mm2"] * 1000, 1),  # N/mm^2 = MPa -> kPa
        "motor_torque_nm": round(force_n * g["pinion_radius_mm"] / 1000 / g["efficiency"], 3),
        "warnings": warnings,
    }


class DummyGripper:
    """Pretend gripper: prints each command and appends it to gripper_log.jsonl."""

    def send(self, cmd):
        cmd = dict(cmd, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        with LOG.open("a") as f:
            f.write(json.dumps(cmd) + "\n")
        print("[gripper] (dummy) ->", json.dumps(cmd))
        return True

    def open(self, width_mm):
        return self.send({"cmd": "open", "width_mm": width_mm})

    def grip(self, plan, angle_deg=0.0):
        return self.send({"cmd": "grip", "width_mm": plan["close_width_mm"], "force_n": plan["force_n"],
                          "pressure_kpa": plan["pressure_kpa"], "torque_nm": plan["motor_torque_nm"],
                          "rotate_tool_deg": round(angle_deg, 1)})


if __name__ == "__main__":  # quick example: a 500 ml plastic bottle lying down
    print(json.dumps(plan_grip(210, 65, 65, "plastic"), indent=2))
