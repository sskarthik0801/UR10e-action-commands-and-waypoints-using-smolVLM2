"""Talk to the robot in plain English. Models and the robot connection stay loaded between requests.

    python chat.py

Examples (type at the  you>  prompt):
    water bottle                      -> find it, measure it (top + side), approach it, come back
    measure the metal bottle          -> same; "metal"/"plastic"/"glass" also sets the material for grip force
    pick up the red can               -> same ("pick up", "grab", "get", "find", "measure" all mean measure)
    go to the bottle                  -> only center the camera over it (no measuring)
    what do you see                   -> the vision model lists the objects in the current picture
    is the bottle lying down?         -> any question ending in "?" is answered from the current picture
    home                              -> move back to home
    help / quit

Safety: every robot task still asks y/N before moving, and stays inside workspace.json.
The words are matched with simple rules (the small vision model is not reliable at understanding
commands) -- the object description itself goes to the object finder as you typed it.
"""
import re

import numpy as np
from PIL import Image

from classify import to_category
from go_to import WORKSPACE, center_on, load_home
from home import fresh_image
from locate import ObjectLocator
from measure import measure_object
from robot import Robot, fmt, load_config

MATERIALS = {"plastic": "plastic", "pet": "plastic", "metal": "metal", "metallic": "metal",
             "aluminum": "metal", "aluminium": "metal", "steel": "metal", "tin": "metal", "glass": "glass"}
MEASURE_WORDS = r"(?:measure|pick up|pick|grab|get|grip|find|fetch|locate|show me|look for|check)"
GOTO_WORDS = r"(?:go to|move to|go over|move over|hover over|look at|point at|center on)"


def clean_object(text):
    """'please pick up the red can for me.' -> 'red can'"""
    t = text.lower().strip().rstrip(".!")
    t = re.sub(r"\b(please|can you|could you|would you|for me|now|thanks|thank you)\b", " ", t)
    t = re.sub(rf"^\s*(?:{MEASURE_WORDS}|{GOTO_WORDS})\b", " ", t.strip())
    t = re.sub(r"^\s*(?:the|a|an|that|this|my)\b", " ", t.strip())
    return re.sub(r"\s+", " ", t).strip(" ,")


def material_of(obj):
    for word, mat in MATERIALS.items():
        if re.search(rf"\b{word}\b", obj):
            return mat
    return "metal" if to_category(obj) == "can" else "unknown"  # cans are (almost) always metal


class Session:
    def __init__(self):
        self.cfg = load_config()
        self.home = load_home()
        if "table_depth_m" not in self.home:
            raise SystemExit("no depth calibration yet -- run: python home.py --calibrate-only")
        if not WORKSPACE.exists():
            raise SystemExit("record the allowed space first: python workspace.py")
        print("[chat] loading models (once) ...")
        self.locator = ObjectLocator()
        self.vlm = self.locator.vlm
        self.bot = None

    def robot(self):
        if self.bot is None:
            self.bot = Robot(self.cfg["robot_ip"])
        return self.bot

    def picture(self):
        return Image.open(fresh_image()).convert("RGB")

    # ---- tasks ----
    def describe(self):
        answer = self.vlm.ask(self.picture(), "List the objects on the table, separated by commas.", max_new_tokens=60)
        print("robot> I see:", answer)

    def question(self, q):
        print("robot>", self.vlm.ask(self.picture(), q, max_new_tokens=60))

    def go_home(self):
        if input("move to home? [y/N] ").lower() == "y":
            self.robot().move_joints(self.home["home_joints"], self.cfg["joint_speed"], self.cfg["joint_accel"])
            print("robot> at home:", fmt(self.robot().tcp_pose()))

    def go_to(self, obj):
        bot = self.robot()
        if input(f"find '{obj}' from home and center the camera over it? [y/N] ").lower() != "y":
            return
        bot.move_joints(self.home["home_joints"], self.cfg["joint_speed"], self.cfg["joint_accel"])
        found = center_on(bot, self.locator, obj, self.home, self.cfg, list(self.home["home_pose"]), ask=False)
        print("robot>", f"I'm over the {obj}." if found else f"I couldn't find the {obj}.")

    def measure(self, obj):
        mat = material_of(obj)
        print(f"robot> measuring '{obj}' (material: {mat})")
        r = measure_object(self.robot(), self.locator, self.home, self.cfg, obj, mat)
        if r is None:
            return print(f"robot> I didn't finish measuring the {obj}.")
        d, g = r["dimensions"], r["grip"]
        h = f"{d['height_mm']:.0f} mm" if d["height_mm"] else "unknown height"
        print(f"robot> The {r['vlm_name']} is {d['length_mm']:.0f} x {d['width_mm']:.0f} mm, {h}. "
              f"Up to {g['worst_case_mass_kg']} kg if full; I'd grip it with {g['force_n']} N "
              f"({g['pressure_kpa']} kPa, {g['motor_torque_nm']} N*m).")

    # ---- dispatch ----
    def handle(self, text):
        t = text.lower().strip()
        if not t:
            return True
        if t in {"quit", "exit", "bye", "q"}:
            return False
        if t in {"help", "?"}:
            print(__doc__)
        elif re.search(r"what (do|can) you see|what'?s on the table|what is on the table|^list|describe", t):
            self.describe()
        elif t.endswith("?"):
            self.question(text)
        elif re.fullmatch(r"(go )?(back )?home", t):
            self.go_home()
        elif re.match(rf"\s*(?:please\s+)?{GOTO_WORDS}\b", t):
            obj = clean_object(text)
            self.go_to(obj) if obj else print("robot> go to what?")
        else:
            obj = clean_object(text)
            self.measure(obj) if obj else print("robot> which object?")
        return True


def main():
    s = Session()
    print("\nrobot> Ready. Tell me an object (e.g. 'measure the water bottle'), 'what do you see', 'help', or 'quit'.")
    try:
        while True:
            try:
                text = input("\nyou> ")
            except EOFError:
                break
            try:
                if not s.handle(text):
                    break
            except KeyboardInterrupt:
                print("\nrobot> stopped that task.")
            except (RuntimeError, TimeoutError) as e:
                print(f"robot> problem: {e}")
                if s.bot is not None:  # reconnect fresh next time
                    s.bot.close()
                    s.bot = None
    finally:
        if s.bot is not None:
            s.bot.close()
        print("robot> bye.")


if __name__ == "__main__":
    main()
