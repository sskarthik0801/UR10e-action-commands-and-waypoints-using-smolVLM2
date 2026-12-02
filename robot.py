"""Small, cautious wrapper around ur_rtde for the UR arm (UR5 / UR10e).

    python robot.py            # connection check: prints where the arm is. Does NOT move it.

Poses are UR style: [x, y, z, rx, ry, rz] in metres + axis-angle radians, in the robot BASE frame
(the same numbers the teach pendant shows under Move > Tool Position when the feature is "Base").
"""
import json
import socket
import sys
import time
from pathlib import Path

CONFIG = Path(__file__).parent / "config.json"
DEFAULTS = {
    "robot_ip": "192.168.55.206",
    "hover_height": 0.20,     # m above the table surface to stop at
    "speed": 0.05,            # m/s for linear moves -- slow on purpose; raise once you trust it
    "accel": 0.1,             # m/s^2
    "joint_speed": 0.3,       # rad/s for the move back to the observation pose
    "joint_accel": 0.3,
    "workspace_margin": 0.05, # m allowed outside the calibrated markers (pointer method only)
    "max_offset_from_home": 0.30,  # m: without workspace.json, never move farther than this from home
    "measure_distance_m": 0.35,  # m: CLOSEST the camera may get to the table (top view + side-view orbit)
    "approach_clearance_m": 0.08,  # m: blind approach stops the camera this far above the object top
    "approach_speed": 0.03,  # m/s for the blind approach (slower)
    "top_fill": 0.5,  # go down until the object is this fraction of the picture width
    "workspace_inner_margin": 0.02,  # m: targets must be at least this far inside the hand-recorded outline
}


def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text()))
    else:
        CONFIG.write_text(json.dumps(cfg, indent=2))
        print(f"[robot] wrote default {CONFIG} -- check robot_ip in it")
    return cfg


class Robot:
    """Reads the arm with ur_rtde (RTDE receive). Moves it by sending plain URScript to port 30002.

    We don't use ur_rtde's control interface: on this lab robot a fieldbus owns the RTDE input
    registers and ur_rtde's control script stops right after it starts. A plain script avoids that.
    """
    SCRIPT_PORT = 30002
    DASHBOARD_PORT = 29999

    def __init__(self, ip, control=True):
        import rtde_receive
        self.ip = ip
        self.r = rtde_receive.RTDEReceiveInterface(ip)
        self.control = control
        if control and not self.in_remote_control():
            self.r.disconnect()
            raise RuntimeError("robot is in LOCAL mode -- switch the pendant to Remote (top right) and retry")

    # ---- reading ----
    def tcp_pose(self):
        return list(self.r.getActualTCPPose())

    def joints(self):
        return list(self.r.getActualQ())

    def _dashboard(self, cmd):
        with socket.create_connection((self.ip, self.DASHBOARD_PORT), timeout=3) as s:
            s.recv(1024)  # welcome line
            s.sendall((cmd + "\n").encode())
            return s.recv(1024).decode().strip()

    def in_remote_control(self):
        return self._dashboard("is in remote control").lower() == "true"

    def _check_safe(self):
        if self.r.getSafetyMode() != 1:  # 1 = NORMAL
            raise RuntimeError(f"robot not in normal safety mode ({self._dashboard('safetystatus')}) -- check the pendant")

    # ---- moving ----
    def _send(self, body):
        script = "def claude_move():\n" + "".join(f"  {line}\n" for line in body) + "end\n"
        with socket.create_connection((self.ip, self.SCRIPT_PORT), timeout=3) as s:
            s.sendall(script.encode())

    def stop(self):
        self._send(["stopj(2.0)"])

    def _wait(self, reached, timeout):
        """Wait until reached() and the arm is still. Raises (and stops the arm) on timeout or safety stop."""
        deadline = time.time() + timeout
        try:
            while time.time() < deadline:
                self._check_safe()
                still = max(abs(v) for v in self.r.getActualQd()) < 0.002
                if reached() and still:
                    return
                time.sleep(0.05)
        except BaseException:   # includes Ctrl+C
            self.stop()
            raise
        self.stop()
        raise RuntimeError("move did not finish in time (refused, out of reach, or blocked?) -- arm stopped. Check the pendant.")

    def move_joints(self, q, speed, accel):
        self._check_safe()
        q = [float(v) for v in q]
        travel = max(abs(a - b) for a, b in zip(q, self.joints()))
        self._send([f"movej([{', '.join(f'{v:.6f}' for v in q)}], a={accel}, v={speed})"])
        self._wait(lambda: max(abs(a - b) for a, b in zip(q, self.joints())) < 0.005,
                   timeout=travel / speed + 10)

    def move_linear(self, pose, speed, accel):
        self._check_safe()
        pose = [float(v) for v in pose]
        dist = lambda: sum((a - b) ** 2 for a, b in zip(pose[:3], self.tcp_pose()[:3])) ** 0.5
        travel = dist()
        self._send([f"movel(p[{', '.join(f'{v:.6f}' for v in pose)}], a={accel}, v={speed})"])
        self._wait(lambda: dist() < 0.002, timeout=travel / speed + 10)

    def close(self):
        self.r.disconnect()


def fmt(pose):
    return "x={:.3f} y={:.3f} z={:.3f} m  rx={:.3f} ry={:.3f} rz={:.3f}".format(*pose)


if __name__ == "__main__":
    cfg = load_config()
    ip = sys.argv[1] if len(sys.argv) > 1 else cfg["robot_ip"]
    print(f"[robot] connecting to {ip} (read only) ...")
    bot = Robot(ip, control=False)
    print("TCP pose:", fmt(bot.tcp_pose()))
    print("joints  :", [round(j, 3) for j in bot.joints()])
    bot.close()
