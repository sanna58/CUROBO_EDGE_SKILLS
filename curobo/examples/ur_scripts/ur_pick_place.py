"""Core UR pick-and-place and bin-pulling motion controller (GUI-free, Behavior Tree based).

Use directly from Python or launch with the Viser GUI via:
    python ur_pick_place_gui.py --config cell_config.yaml

Needs next to it: ur_motion.py, ur_bt_behaviors.py, ur_bt_trees.py,
                  vision_client.py, robotiq_gripper.py
"""
import copy
import math
import threading
from pathlib import Path

import numpy as np
import py_trees
import yaml
from py_trees.common import Access, Status

from ur_bt_behaviors import (
    POSE_KEYS,
    offset,
    pose_T,
    safe_call,
)
from ur_bt_trees import (
    build_go_home_tree,
    build_pick_and_place_tree,
    build_pick_order_tree,
    build_pull_bin_tree,
    build_pull_bins_tree,
    run_tree,
)
from ur_motion import Aborted, Kinematics, Motion, make_T


class PickPlaceController:
    def __init__(
        self,
        config_path,
        on_state=None,
        on_path=None,
        on_order_change=None,
        on_tree_change=None,
    ):
        self.cfg = yaml.safe_load(Path(config_path).read_text())
        self.urdf, self.tool_link = self._robot_model()

        self._on_state = on_state or (lambda q: None)
        self._on_path = on_path or (lambda pts: None)
        self._on_order_change = on_order_change or (lambda: None)
        self._on_tree_change = on_tree_change or (lambda text: None)

        self.bb_namespace = f"ur_{id(self)}"
        self.active_tree = None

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

    # ===================================================================== behavior tree status
    def tree_snapshot(self):
        if self.active_tree is None:
            return "(idle)"
        return py_trees.display.unicode_tree(self.active_tree.root, show_status=True)

    def notify_tree(self):
        self._on_tree_change(self.tree_snapshot())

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
        root = build_go_home_tree(self, fixed_name=name, settle=settle)
        return run_tree(self, root) == Status.SUCCESS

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
    safe_call = staticmethod(safe_call)

    def pull_bin(self, part):
        bb = py_trees.blackboard.Client(name="pull_bin", namespace=self.bb_namespace)
        bb.register_key(key="current_part", access=Access.WRITE)
        bb.register_key(key="latched", access=Access.WRITE)
        bb.current_part = part
        bb.latched = False
        return run_tree(self, build_pull_bin_tree(self)) == Status.SUCCESS

    def pull_bins(self, names):
        return run_tree(self, build_pull_bins_tree(self, names)) == Status.SUCCESS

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
        bb = py_trees.blackboard.Client(name="pick_and_place", namespace=self.bb_namespace)
        for key in ("op", "part", "grasps", "hose", "home_target", "T_grasp", "pick_status"):
            bb.register_key(key=key, access=Access.WRITE)
        bb.op = op
        bb.part = part
        bb.grasps = grasps
        bb.hose = hose
        bb.home_target = op["name"]
        bb.T_grasp = None
        bb.pick_status = "pick_failed"
        run_tree(self, build_pick_and_place_tree(self))
        return bb.pick_status

    def drop_back(self, part, T_g):
        above = offset(T_g, [0, 0, self.cfg["grasp"]["bin_drop_height"]])
        if not self.motion.move_j_pose(above, label="above pick pose"):
            return "place_failed"
        self.set_gripper(closed=False)
        print(f"[drop-back] {part} released above the pick pose")
        return "grasp_failed"

    def run_order(self, hose):
        return run_tree(self, build_pick_order_tree(self, hose=hose)) == Status.SUCCESS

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
            self.active_tree = None
            if not self.motion.connected:
                self.motion.q = np.radians(self.cfg["home_default"][:6])
            self._on_state(self.motion.joints())
            self.notify_tree()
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
