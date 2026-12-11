"""Core UR pick-and-place and bin-pulling motion controller (GUI-free).

Use directly from Python or launch with the Viser GUI via:
    python ur_pick_place_gui.py --config cell_config.yaml

Needs next to it: ur_motion.py, vision_client.py, robotiq_gripper.py
"""
import copy
import math
import sys
import threading
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from ur_motion import Aborted, Kinematics, Motion, make_T

POSE_KEYS = ["x", "y", "z", "qw", "qx", "qy", "qz"]

# ---- bin pulling geometry ----
EDGE_Z_OFFSET = -0.05
SWEEP_LENGTH = 0.30
SWEEP_DIR_WORLD = np.array([0.0, 1.0, 0.0])
HOVER_DIR_WORLD = np.array([0.0, 0.0, 1.0])
TOOL_IN_BOX = R.from_euler("x", 90, degrees=True) * R.from_euler("z", 90, degrees=True)
LATCH_ROLL_FIX = R.from_euler("z", 90, degrees=True)
HOVER_APPROACH_DIST = 0.05
UNHOOK_OFFSET = np.array([0.0, 0.0, -0.05])
UNHOOK_FLANGE_ROT_DEG = 90.0
UNHOOK_RETRACT_DIST = 0.20
ROTATE_ANGLE_DEG = 0.5
BIN_VIEW_Z_OFFSET = 0.60
BIN_VIEW_BACK_OFFSET = 0.30
BIN_VIEW_ROLL_DEG = 180.0


def pose_T(d):
    return make_T([float(d[k]) for k in "xyz"], [float(d[k]) for k in ("qw", "qx", "qy", "qz")])


def tool_pose(pos, rot):
    T = np.eye(4)
    T[:3, :3] = rot.as_matrix()
    T[:3, 3] = pos
    return T


def offset(T, delta):
    out = T.copy()
    out[:3, 3] += delta
    return out


class PickPlaceController:
    def __init__(self, config_path, on_state=None, on_path=None, on_order_change=None):
        self.cfg = yaml.safe_load(Path(config_path).read_text())
        self.urdf, self.tool_link = self._robot_model()

        self._on_state = on_state or (lambda q: None)
        self._on_path = on_path or (lambda pts: None)
        self._on_order_change = on_order_change or (lambda: None)

        self.static_obstacles = []
        self.operations = []
        self.processed = set()
        self.pulled = set()
        self.ordered, self.remaining = {}, {}
        self.home_override = {"pulled_ok": False, "joints": None}
        self.use_vision = not self.cfg["vision"].get("simulate", False)
        self.gripper = None
        self.busy = threading.Lock()

        self.kin = Kinematics(self.urdf, self.tool_link, self.cfg["robot"]["base_link"], self.cfg["robot"]["flange_link"])
        self.motion = Motion(self.kin, self.cfg, self.obstacles, self._on_state,
                             self._on_path, lambda _: None)
        self.load_scene_file()

    # ===================================================================== config
    def _robot_model(self):
        r = self.cfg["robot"]
        urdf, tool = r.get("urdf_path"), r.get("tool_link")
        if not (urdf and tool):
            path = Path(r["curobo_robot_yml"]).expanduser()
            data = yaml.safe_load(path.read_text())
            kin = data.get("robot_cfg", data)["kinematics"]
            tool = tool or (kin.get("tool_frames") or [kin.get("ee_link")])[0]
            if not urdf:
                rel = Path(kin["urdf_path"])
                content = path.parents[2]           # .../content/configs/robot/x.yml
                options = [rel, content / "assets" / rel, path.parent / rel]
                urdf = next((str(p) for p in options if p.is_file()), None)
                if urdf is None:
                    raise FileNotFoundError(f"URDF '{rel}' not found - set robot.urdf_path in the config")
        return str(Path(urdf).expanduser()), tool

    def home_joints(self, name):
        """UR-order joints in radians."""
        if self.home_override["joints"] is not None and not str(name).endswith("_bin_pull"):
            return self.home_override["joints"]
        row = self.cfg["home_positions"].get(name) if name else None
        if row is None:
            if name:
                print(f"[home] no home position '{name}' - using the default")
            row = self.cfg["home_default"]
        return np.radians(row[:6])

    # ===================================================================== obstacles
    def obstacles(self):
        return self.static_obstacles

    def load_scene_file(self):
        self.static_obstacles = []
        path = self.cfg.get("scene_file")
        if not path:
            return
        p = Path(path).expanduser()
        if not p.is_file():
            print(f"[warn] scene file not found: {p}")
            return
        data = yaml.safe_load(p.read_text()) or {}
        for name, c in (data.get("cuboid") or {}).items():
            self.static_obstacles.append((name, make_T(c["pose"][:3], c["pose"][3:]), list(c["dims"])))

    # ===================================================================== gripper
    def set_gripper(self, closed):
        self.motion.check_stop()
        if self.motion.connected:
            self.gripper.move_and_wait_for_pos(255 if closed else 0, 255, 255)
        self.motion.check_stop()

    def holding(self):
        if not self.motion.connected:
            return True
        g = self.gripper
        status = type(g).ObjectStatus(g._get_var(g.OBJ))
        ok = status == type(g).ObjectStatus.STOPPED_INNER_OBJECT
        print(f"[gripper] position={g._get_var(g.POS)}, status={status.name} -> "
              f"{'holding object' if ok else 'EMPTY'}")
        return ok

    # ===================================================================== common moves
    def lift(self, height):
        """Straight up by `height` in the base frame."""
        return self.motion.move_l(offset(self.motion.tool_T(), [0, 0, height]),
                                  label=f"lift {height:.2f} m")

    def go_home(self, name=None, settle=True):
        if name is None:
            name = self.home_name_for_order()
        q = self.home_joints(name)
        if np.abs(self.motion.joints() - q).max() < 0.02:
            return True
        label = f"moveJ home ({name or 'default'})"
        if not self.motion.move_j(q, label=label):
            print("[home] trying a straight lift before retrying")
            height = self.cfg["motion"]["retreat_height"]
            if not (self.lift(height) and self.motion.move_j(q, label=label)):
                return False
        if settle:
            self.motion.sleep(self.cfg["vision"]["settle_s"])
        return True

    def home_name_for_order(self):
        names = list(self.ordered)
        if not names:
            return None
        if any(f"{p}_box" not in self.pulled for p in names):
            return f"{names[0]}_bin_pull"
        return names[0]

    def turn_wrist3(self, target_rad):
        q = self.motion.joints()
        q[5] = target_rad
        return self.motion.move_j(q, label=f"wrist_3 to {math.degrees(target_rad):.0f} deg")

    # ===================================================================== bin pulling
    @staticmethod
    def safe_call(fn, *args, **kwargs):
        """A failing vision service is an ordinary failure (recover), not a robot fault."""
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"[vision] {fn.__name__} failed: {e}")
            return None

    def pull_bin(self, part):
        box = f"{part}_box"
        latched = ok = False
        try:
            if not self.go_home():
                return False
            if self.use_vision:
                import vision_client as vision
                bin_pose = self.safe_call(vision.detect_bins, self.motion.tool_T(), bin_name=part)
                if bin_pose is None:
                    print(f"{box} not detected")
                    return False
                latch = self.safe_call(vision.detect_latch_point, self.motion.tool_T(), bin_name=part)
                if latch is None or "qw" not in latch:
                    print("No latching point - pull cancelled")
                    return False
            else:
                print(f"[pull_bin] Vision Client disabled - using dummy poses for {box}")
                dummy = dict(zip(POSE_KEYS, self.cfg["vision"]["simulated_grasp"]))
                bin_pose = dummy
                latch = dummy

            T_bin = pose_T(bin_pose)
            edge = np.array([latch["x"], latch["y"], latch["z"]], dtype=float)
            rot = R.from_quat([latch["qx"], latch["qy"], latch["qz"], latch["qw"]]) * LATCH_ROLL_FIX
            sweep = (rot * TOOL_IN_BOX.inv()).apply(SWEEP_DIR_WORLD) * SWEEP_LENGTH
            unit = sweep / np.linalg.norm(sweep)
            hover = edge + HOVER_DIR_WORLD * EDGE_Z_OFFSET
            unhook = hover + sweep + UNHOOK_OFFSET
            m = self.motion

            if not m.move_j_pose(tool_pose(hover + unit * HOVER_APPROACH_DIST, rot), label="pre-hover"):
                return False
            if not m.move_l(tool_pose(hover, rot), label="run-in under the edge"):
                return False
            latched = True       # set before moving: a partial move may already be hooked
            if not m.move_l(tool_pose(edge, rot), label="hook the edge"):
                return False
            if not m.move_l(tool_pose(edge + sweep, rot), label="pull the bin"):
                return False
            T_bin = offset(T_bin, sweep)
            if not m.move_l(tool_pose(unhook, rot), label="unhook"):
                return False
            latched = False
            T_bin = T_bin @ tool_pose([0, 0, 0], R.from_euler("y", ROTATE_ANGLE_DEG, degrees=True))
            if not m.move_l(tool_pose(unhook + unit * UNHOOK_RETRACT_DIST, rot), label="retract"):
                return False

            # look straight down into the pulled bin
            center, up = T_bin[:3, 3], T_bin[:3, 2].copy()
            up *= -1.0 if up[2] < 0 else 1.0
            z = -up
            y = unit - np.dot(unit, z) * z
            y /= np.linalg.norm(y)
            to_base = y if np.dot(y, -center) >= 0 else -y
            view = center + up * BIN_VIEW_Z_OFFSET + to_base * BIN_VIEW_BACK_OFFSET
            x = np.cross(y, z)
            R_view = R.from_matrix(np.column_stack([x / np.linalg.norm(x), y, z]))
            R_view = R_view * R.from_euler("z", BIN_VIEW_ROLL_DEG, degrees=True)
            ok = m.move_j_pose(tool_pose(view, R_view), label="bin viewing pose")
            return ok
        finally:
            # Recovery runs only for ordinary failures. After an e-stop or a robot fault
            # the exception is propagating and the robot must not move again.
            if not ok and sys.exc_info()[0] is None:
                if latched:
                    q6 = self.motion.joints()[5]
                    delta = math.radians(UNHOOK_FLANGE_ROT_DEG)
                    if q6 + delta > self.kin.upper[5] - 0.05:
                        delta = -delta
                    self.turn_wrist3(q6 + delta)
                if not self.go_home():
                    print("Could not reach home")

    def pull_bins(self, names):
        self.home_override.update(pulled_ok=False, joints=None)
        if not self.go_home():
            print("Could not reach home")
            return
        for part in names:
            box = f"{part}_box"
            if box in self.pulled:
                continue
            print(f"=== Pulling {box} ===")
            if not self.pull_bin(part):
                print(f"Stopping: {box} was not pulled")
                return
            self.pulled.add(box)
        self.home_override["pulled_ok"] = True
        print("All boxes for the order are pulled")

    # ===================================================================== detection
    def detect(self, op, success, hose):
        """-> list of grasp pose dicts in the base frame."""
        v = self.cfg["vision"]
        if not self.use_vision:
            print(f"[detect] Vision Client disabled - using dummy grasp for {op['name']}")
            return [dict(zip(POSE_KEYS, v["simulated_grasp"]))]
        import vision_client as vision
        grasps, _, _ = vision.detect_grasp_and_cuboid(
            self.motion.tool_T(), success=success, part=op["name"],
            service=self.cfg["hose"]["service"] if hose else "bin-picking")
        return grasps

    # ===================================================================== pick and place
    def approach_grasp(self, part, grasps):
        """Try the ranked grasps. A candidate is checked completely before the robot moves.
        Returns the grasp transform or None."""
        m, g_cfg = self.motion, self.cfg["grasp"]
        for rank, grasp in enumerate(grasps, 1):
            T_g = pose_T(grasp)
            T_pre = offset(T_g, -T_g[:3, 2] * g_cfg["approach_dist"])

            stored = self.cfg["home_positions"].get(f"{part}_grasp") if rank == 1 else None
            if stored is not None:
                pre = m.plan_j(np.radians(stored[:6]), label="pre-grasp")
            else:
                pre = m.plan_j_pose(T_pre, label="pre-grasp")
            ok = pre is not None and m.plan_l(T_g, q_start=pre[-1], label="approach") is not None
            if ok:
                ok = m.move_j(pre[-1], label="moveJ to pre-grasp")
            if ok:
                self.set_gripper(closed=False)
                m.sleep(0.3)
                ok = m.move_l(T_g, label="straight approach", guard=True,
                              speed=g_cfg["approach_speed"])
            if ok:
                print(f"[grasp] candidate {rank}/{len(grasps)} used")
                return T_g
            print(f"[grasp] candidate {rank}/{len(grasps)} rejected")
        return None

    def pick_and_place(self, op, part, grasps, hose):
        """Returns 'done', 'pick_failed', 'grasp_failed' or 'place_failed'."""
        m, g_cfg = self.motion, self.cfg["grasp"]
        T_g = self.approach_grasp(part, grasps)
        if T_g is None:
            return "pick_failed"
        self.set_gripper(closed=True)

        # straight back along the tool axis, then straight up
        retract = offset(m.tool_T(), -m.tool_T()[:3, 2] * g_cfg["approach_dist"])
        height = self.cfg["hose"]["lift_height"] if hose else g_cfg["lift_height"]
        if not (m.move_l(retract, label="retract along tool") and self.lift(height)):
            print("Could not lift after grasp - the robot may be holding the part")
            return "place_failed"
        if not self.go_home(op["name"], settle=False):
            return "place_failed"

        if not self.holding():
            self.set_gripper(closed=False)
            return "grasp_failed"

        if hose:
            if not self.turn_wrist3(math.radians(self.cfg["hose"]["wrist3_deg"])):
                return "place_failed"
            m.sleep(self.cfg["vision"]["settle_s"])
            if not self.use_vision:
                print("[hose] Vision Client disabled - assuming grasp accepted")
            else:
                accepted = False
                try:
                    import vision_client as vision
                    accepted, _, _ = vision.get_hose_cuboids(m.tool_T())
                except Exception as e:
                    print(f"[hose] get_hose_cuboids failed: {e}")
                if not accepted:
                    print("[hose] grasp not accepted - dropping it from the current position")
                    self.set_gripper(closed=False)
                    return "grasp_failed"

        row = self.cfg["home_positions"].get("drop_zone")
        if row is not None and m.move_j(np.radians(row[:6]), label="moveJ to drop zone"):
            self.set_gripper(closed=False)
            return "done"
        print("No 'drop_zone' in the config" if row is None else "Place move refused")
        return self.drop_back(part, T_g)

    def drop_back(self, part, T_g):
        above = offset(T_g, [0, 0, self.cfg["grasp"]["bin_drop_height"]])
        if not self.motion.move_j_pose(above, label="above pick pose"):
            return "place_failed"
        self.set_gripper(closed=False)
        print(f"[drop-back] {part} released above the pick pose")
        return "grasp_failed"

    def run_order(self, hose):
        if self.home_override["pulled_ok"] and self.home_override["joints"] is None:
            self.home_override["joints"] = self.motion.joints()
            print("[home] using the post-pull pose as home for this order")
        n_placed, attempts, last_ok, last_name = 0, {}, True, next(iter(self.ordered), None)
        while any(v > 0 for v in self.remaining.values()):
            op = next((o for o in self.operations if o["object_id"] not in self.processed), None)
            if op is None:
                print("Operation list exhausted")
                break
            oid, last_name = op["object_id"], op["name"]
            if not self.go_home(op["name"]):
                print("Could not reach home - stopping")
                return

            grasps = []
            for attempt in range(1, self.cfg["vision"]["retries"] + 1):
                self.motion.check_stop()
                try:
                    grasps = self.detect(op, last_ok, hose)
                except Exception as e:
                    print(f"[detect] failed: {e}")
                    grasps = []
                if grasps:
                    break
                print(f"[detect] no {op['name']} found (attempt {attempt})")
            if not grasps:
                self.processed.add(oid)
                continue

            part = f"{op['name']}_{oid}"
            print(f"=== Pick and place {part} ({len(grasps)} candidate(s)) ===")
            status = self.pick_and_place(op, part, grasps, hose)
            last_ok = status != "pick_failed"

            if status == "grasp_failed":
                attempts[oid] = attempts.get(oid, 0) + 1
                print(f"Grasp failed (attempt {attempts[oid]}/{self.cfg['grasp']['max_retries']})")
                if attempts[oid] >= self.cfg["grasp"]["max_retries"]:
                    self.processed.add(oid)
                continue
            if status == "place_failed":
                print(f"Stopping: the robot may still be holding {part}")
                return
            self.processed.add(oid)
            if status == "done":
                n_placed += 1
                self.remaining[op["name"]] -= 1
                self._on_order_change()
        print(f"Finished: {n_placed} part(s) placed")
        print("Order complete" if not any(self.remaining.values()) else "Order NOT complete")
        if not self.go_home(last_name):
            print("Could not reach home")

    # ===================================================================== jobs and control
    def start(self, job, *args):
        """Run one job at a time in a worker thread."""
        if self.motion.stop.is_set():
            print("E-stop active - release it first")
            return None
        if not self.busy.acquire(blocking=False):
            print("Robot is busy")
            return None

        def run():
            try:
                job(*args)
            except Aborted:
                print("Stopped")
            except Exception as e:
                self.motion.stop.set()      # unknown robot state: latch until released
                if self.motion.connected:
                    self.motion.ctl.stopJ(3.0)
                print(f"!!! {type(e).__name__}: {e} - check the robot, then Release E-Stop")
            finally:
                self.busy.release()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def on_pull(self):
        missing = [p for p in self.ordered if f"{p}_box" not in self.pulled]
        if not self.ordered or not missing:
            print("No active order" if not self.ordered else "All bins already pulled")
            return None
        return self.start(self.pull_bins, missing)

    def on_pick(self, hose=False):
        hose_part = self.cfg["hose"]["part"]
        if not any(self.remaining.values()):
            print("No active order - place an order first")
            return None
        if hose and set(self.ordered) != {hose_part}:
            print(f"Hose Picking only works with an order of {hose_part}")
            return None
        return self.start(self.run_order, hose)

    def place_order(self, counts):
        if self.busy.locked():
            print("Cannot change the order while the robot is busy")
            return False
        counts = {p: int(n) for p, n in counts.items() if int(n) > 0}
        if not counts:
            print("Order is empty")
            return False
        names = [p for p, n in counts.items() for _ in range(n)]
        self.operations = [{"object_id": i, "name": p} for i, p in enumerate(names, 1)]
        self.processed.clear()
        self.ordered, self.remaining = copy.copy(counts), copy.copy(counts)
        self.home_override.update(pulled_ok=False, joints=None)
        self._on_order_change()
        print(f"Order placed: {len(names)} operation(s)")
        return True

    def clear_order(self):
        if self.busy.locked():
            print("Stop the robot first")
            return
        self.ordered, self.remaining, self.operations = {}, {}, []
        self.processed.clear()
        self.home_override.update(pulled_ok=False, joints=None)
        self._on_order_change()

    def estop(self):
        self.motion.stop.set()         # the worker thread stops the robot within a few ms
        print("!!! STOP !!!")
        if self.gripper is not None:
            try:
                self.gripper._set_var("GTO", 0)
            except Exception as e:
                print(f"[estop] gripper stop failed: {e}")

    def release(self):
        if self.busy.locked():
            print("[estop] worker still winding down - try again in a moment")
            return
        self.motion.stop.clear()
        self._on_state(self.motion.joints())
        print("E-stop released")

    def refresh(self):
        was_stopped = self.motion.stop.is_set()
        self.motion.stop.set()
        if not self.busy.acquire(timeout=5.0):
            print("Worker did not stop - try again")
            return
        try:
            self.load_scene_file()
            self.pulled.clear()
            self.processed.clear()
            if not self.motion.connected:
                self.motion.q = np.radians(self.cfg["home_default"][:6])
            self._on_state(self.motion.joints())
        finally:
            self.busy.release()
            if not was_stopped:
                self.motion.stop.clear()
        self.clear_order()
        print("Refreshed")

    def connect_robot(self):
        if self.busy.locked():
            print("Cannot connect or disconnect while the robot is busy")
            return False
        m = self.motion
        if m.connected:
            return True
        try:
            import rtde_control
            import rtde_receive
            import robotiq_gripper
            ip = self.cfg["robot"]["ip"]
            ctl = rtde_control.RTDEControlInterface(ip)
            rcv = rtde_receive.RTDEReceiveInterface(ip)
            gripper = robotiq_gripper.RobotiqGripper()
            gripper.connect(ip, self.cfg["robot"]["gripper_port"])
            gripper.activate()
            if self.kin.tcp_offset is not None:
                ctl.setTcp([float(x) for x in self.kin.tcp_offset])
            else:
                print("[warn] flange_link not in URDF - the pendant TCP is used for moveL")
            m.ctl, m.rcv, self.gripper = ctl, rcv, gripper
            self._on_state(m.joints())
            print(f"Connected to UR robot at {ip}")
            return True
        except Exception as e:
            print(f"Failed to connect: {e}")
            return False

    def disconnect_robot(self):
        if self.busy.locked():
            print("Cannot connect or disconnect while the robot is busy")
            return False
        m = self.motion
        if m.connected:
            m.joints()
            m.ctl.stopScript()
            m.ctl = m.rcv = self.gripper = None
            print("Disconnected from robot")
        return True
