"""Focused unit tests for the pick_place_panda Behavior Trees (GPU/robot/DB-free)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import py_trees
from py_trees.common import Status
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from panda_bt_trees import (
    build_panda_pick_order_tree,
    build_panda_pull_bins_tree,
    run_panda_tree,
)


class FakePandaContext:
    """In-memory mock of _PandaBTContext to test all BT branches deterministically."""

    POSE_KEYS = ["x", "y", "z", "qw", "qx", "qy", "qz"]
    DETECT_RETRIES = 2
    MAX_GRASP_RETRIES = 2
    EDGE_Z_OFFSET = -0.05
    SWEEP_LENGTH = 0.30
    HOVER_DIR_WORLD = np.array([0.0, 0.0, 1.0])
    LATCH_ROLL_FIX = R.from_euler("z", 90, degrees=True)
    HOVER_APPROACH_DIST = 0.05
    UNHOOK_OFFSET = np.array([0.0, 0.0, -0.05])
    UNHOOK_FLANGE_ROT_DEG = 90.0
    UNHOOK_RETRACT_DIST = 0.20
    ROTATE_ANGLE_DEG = 0.5
    BIN_VIEW_Z_OFFSET = 0.60
    BIN_VIEW_BACK_OFFSET = 0.30
    BIN_VIEW_ROLL_DEG = 180.0
    BIN_DROP_HEIGHT = 0.20
    APPROACH_SPEED_MPS = 0.10
    HOSE_WRIST3_TARGET_DEG = 165.0
    HOSE_REJECT_DROP_DIST = 0.20

    def __init__(self, order_counts, real_robot=False):
        self.bb_namespace = f"fake_panda_{id(self)}"
        self.active_tree = None
        self.bin_pull_planner = object()
        self.obstacle_frames = {}
        self.pulled_boxes = set()
        self.processed_ids = set()
        self.order_ordered = dict(order_counts)
        self.order_remaining = dict(order_counts)
        self.order_home_override = {"pulled_ok": False, "joints": None}
        self.contact = {"hit": False}

        self._moving = True
        self._stopped = False
        self._real_robot = real_robot
        self._holding = True
        self._hose_accepted = True
        self._hose_cuboids = [{"x": 0.0, "y": 0.0, "z": 0.0, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                               "sx": 0.1, "sy": 0.1, "sz": 0.1}]
        self._drop_q = [0.1] * 6 + [0.0]

        self.vision_rows = {}
        oid = 1
        for pn, count in order_counts.items():
            for _ in range(count):
                self.vision_rows[oid] = {"object_id": oid, "name": pn, **{k: None for k in self.POSE_KEYS}}
                oid += 1

        self.events = []
        self.snapshots = []
        self.fail_on = {}  # event_name -> remaining fail count

    def _fail(self, key):
        n = self.fail_on.get(key, 0)
        if n > 0:
            self.fail_on[key] = n - 1
            return True
        return False

    def notify_tree(self):
        if self.active_tree is not None:
            self.snapshots.append(py_trees.display.unicode_tree(self.active_tree.root, show_status=True))

    def is_moving(self):
        return self._moving

    def stopped(self):
        return self._stopped

    def is_real_robot(self):
        return self._real_robot

    def open_gripper(self):
        self.events.append("open_gripper")

    def close_gripper(self):
        self.events.append("close_gripper")

    def is_gripper_holding(self):
        return self._holding

    def zero_ft_sensor(self):
        self.events.append("zero_ft")

    def read_force_baseline(self):
        return np.zeros(3)

    def sync_robot_state(self):
        pass

    def current_tool_T(self, sync=True):
        T = np.eye(4)
        T[:3, 3] = [0.4, 0.1, 0.5]
        return T

    def capture_current_ur_joints_with_gripper(self):
        return [0.0, -1.5, 1.5, -1.5, -1.5, 0.0, 0.0]

    def make_T(self, pos, wxyz):
        T = np.eye(4)
        T[:3, :3] = R.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
        T[:3, 3] = pos
        return T

    def box_for(self, part_name):
        return f"{part_name}_box"

    def move_to_home(self, name=None, active_planner=None):
        self.events.append(("move_to_home", name))
        return not self._fail("move_to_home")

    def move_to_joints(self, q_ur, tol=0.02, attach=None):
        tag = "move_to_drop" if q_ur == self._drop_q else "move_to_joints"
        self.events.append((tag, attach[0] if attach else None))
        return not self._fail(tag)

    def go_to(self, pos, quat_wxyz, attach=None, linear_axis=None, force_guard=None, speed_mps=None, active_planner=None):
        self.events.append("go_to")
        return not self._fail("go_to")

    def go_linear(self, target, R_tool, tool_quat, attach=None, fallback_steps=3, force_guard=None, speed_mps=None, active_planner=None):
        self.events.append("go_linear")
        return not self._fail("go_linear")

    def rotate_flange_deg(self, angle_deg=90.0, duration_s=1.0):
        self.events.append(("rotate_flange_deg", angle_deg))
        return True

    def set_wrist3_deg(self, target_deg, attach=None, max_vel_rad_s=1.5):
        self.events.append(("set_wrist3_deg", target_deg))
        return not self._fail("set_wrist3_deg")

    def home_joints_for(self, name):
        return [0.0] * 7

    def grasp_joints_for(self, part_name):
        return None

    def drop_joints(self):
        return self._drop_q

    def detect_bins(self, T_base_tcp, bin_name):
        self.events.append(("detect_bins", bin_name))
        if self._fail("detect_bins"):
            return None
        return {"x": 0.6, "y": 0.0, "z": 0.2, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}

    def detect_latch_point(self, T_base_tcp, bin_name):
        self.events.append(("detect_latch_point", bin_name))
        if self._fail("detect_latch_point"):
            return None
        qx, qy, qz, qw = R.from_euler("y", 90, degrees=True).as_quat()
        return {"x": 0.5, "y": 0.0, "z": 0.25, "qw": float(qw), "qx": float(qx), "qy": float(qy), "qz": float(qz)}

    def get_hose_cuboids(self, T_base_tcp):
        self.events.append("get_hose_cuboids")
        return self._hose_accepted, self._hose_cuboids, None

    def run_detection(self, op_row, success=True, hose=False):
        self.events.append(("run_detection", op_row["object_id"], success, hose))
        if self._fail("run_detection"):
            return [], None, {"x": 0.6, "y": 0.0, "z": 0.2, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}
        grasp = {"x": 0.6, "y": 0.0, "z": 0.3, "qw": 0.0, "qx": 1.0, "qy": 0.0, "qz": 0.0}
        cuboid = {**grasp, "sx": 0.1, "sy": 0.1, "sz": 0.1}
        bin_pose = {"x": 0.6, "y": 0.0, "z": 0.2, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}
        return [grasp], cuboid, bin_pose

    def add_or_move_part(self, asset_name, pose, instance_name=None):
        name = instance_name or asset_name
        self.obstacle_frames[name] = SimpleNamespace(
            position=(pose["x"], pose["y"], pose["z"]),
            wxyz=(pose["qw"], pose["qx"], pose["qy"], pose["qz"]),
        )
        return name

    def add_vision_part(self, v, cuboid):
        name = f"{v['name']}_{v['object_id']}"
        self.obstacle_frames[name] = SimpleNamespace(
            position=(v["x"], v["y"], v["z"]),
            wxyz=(v["qw"], v["qx"], v["qy"], v["qz"]),
        )
        return name

    def replace_part_with_cuboids(self, part_name, cuboids, T_base_tcp):
        self.events.append(("replace_part_with_cuboids", part_name, len(cuboids)))

    def remove_part(self, part_name):
        self.obstacle_frames.pop(part_name, None)
        self.events.append(("remove_part", part_name))

    def snap_rack_to_bin(self, bin_pose, rack_name="rack_a"):
        self.events.append("snap_rack_to_bin")

    def rotate_part_about_axis(self, part_name, axis, angle_deg):
        self.events.append(("rotate_part", part_name, axis, angle_deg))

    def update_obstacles(self):
        self.events.append("update_obstacles")

    def get_part_collision_names(self, part_name):
        return [f"{part_name}_col"]

    def set_part_collision_enabled(self, part_name, enabled):
        self.events.append(("set_col", part_name, enabled))

    def sync_part_colliders(self, part_name):
        self.events.append(("sync_col", part_name))

    def attach_box(self, box_name):
        self.events.append(("attach_box", box_name))
        return np.eye(4)

    def attach_part_spheres(self, part_name, cols):
        self.events.append(("attach_spheres", part_name))

    def detach_part_spheres(self, cols):
        self.events.append("detach_spheres")

    def clear_attached_spheres(self):
        self.events.append("clear_spheres")

    def set_attached_idx(self, val):
        pass

    def vision_update(self, object_id, values):
        self.vision_rows[object_id].update(values)

    def get_vision_row(self, object_id):
        return self.vision_rows.get(object_id)

    def has_pose(self, v):
        return all(v.get(k) is not None for k in self.POSE_KEYS)

    def next_pending_vision_row(self):
        for oid in sorted(self.vision_rows):
            if oid not in self.processed_ids:
                return self.vision_rows[oid]
        return None

    def order_active(self):
        return any(v > 0 for v in self.order_remaining.values())

    def order_mark_done(self, part_name):
        if self.order_remaining.get(part_name, 0) > 0:
            self.order_remaining[part_name] -= 1


def test_pull_bins_success():
    ctx = FakePandaContext({"part_a": 1, "part_b": 1})
    status = run_panda_tree(ctx, build_panda_pull_bins_tree(ctx, ["part_a", "part_b"]))
    assert status == Status.SUCCESS
    assert ctx.pulled_boxes == {"part_a_box", "part_b_box"}
    assert ctx.order_home_override["pulled_ok"] is True
    assert any("PullBinsOrder" in s for s in ctx.snapshots)


def test_pull_bin_latched_recovery():
    ctx = FakePandaContext({"part_a": 1})
    # 1st go_linear = RunInUnderEdge (succeeds), 2nd go_linear = AttachAndPullBin (fails after HookBinEdge latched=True)
    calls = {"n": 0}

    def fail_on_second_linear(*args, **kwargs):
        calls["n"] += 1
        ctx.events.append("go_linear")
        return calls["n"] != 2

    ctx.go_linear = fail_on_second_linear
    status = run_panda_tree(ctx, build_panda_pull_bins_tree(ctx, ["part_a"]))
    assert status == Status.FAILURE
    assert "part_a_box" not in ctx.pulled_boxes
    assert ("rotate_flange_deg", 90.0) in ctx.events
    assert ("set_col", "part_a_box", True) in ctx.events


def test_pick_order_success_and_drop_back_retry():
    ctx = FakePandaContext({"part_a": 1})
    ctx.order_home_override["pulled_ok"] = True
    # Fail first move_to_drop -> triggers DropBackInBin -> grasp_failed -> retries and succeeds on 2nd attempt
    ctx.fail_on["move_to_drop"] = 1

    status = run_panda_tree(ctx, build_panda_pick_order_tree(ctx, hose=False))
    assert status == Status.SUCCESS
    assert ctx.order_remaining["part_a"] == 0
    assert ctx.order_home_override["joints"] is not None
    assert ("remove_part", "part_a_1") in ctx.events


def test_pick_order_detection_missing_still_snaps_bin_and_skips():
    ctx = FakePandaContext({"part_a": 1})
    ctx.fail_on["run_detection"] = 5

    status = run_panda_tree(ctx, build_panda_pick_order_tree(ctx, hose=False))
    assert status == Status.SUCCESS
    assert "part_a_box" in ctx.obstacle_frames  # bin snapped even though grasps failed
    assert 1 in ctx.processed_ids
    assert ctx.order_remaining["part_a"] == 1


def test_hose_pick_accepted_replaces_cuboids():
    ctx = FakePandaContext({"part_d": 1})
    status = run_panda_tree(ctx, build_panda_pick_order_tree(ctx, hose=True))
    assert status == Status.SUCCESS
    assert ctx.order_remaining["part_d"] == 0
    assert ("set_wrist3_deg", 165.0) in ctx.events
    assert ("replace_part_with_cuboids", "part_d_1", 1) in ctx.events


def test_hose_pick_rejected_drops_and_exhausts_retries():
    ctx = FakePandaContext({"part_d": 1}, real_robot=True)
    ctx._hose_accepted = False
    status = run_panda_tree(ctx, build_panda_pick_order_tree(ctx, hose=True))
    assert status == Status.SUCCESS
    assert 1 in ctx.processed_ids
    assert ctx.order_remaining["part_d"] == 1
    assert ctx.events.count("get_hose_cuboids") == ctx.MAX_GRASP_RETRIES


def test_pick_order_timing_breakdown():
    from bt_common import OperationTimer

    logs = []
    ctx = FakePandaContext({"part_a": 1})
    ctx.timer = OperationTimer(log=logs.append)

    orig_home = ctx.move_to_home
    orig_go_to = ctx.go_to
    orig_go_linear = ctx.go_linear
    orig_joints = ctx.move_to_joints

    def timed_home(name=None, active_planner=None):
        ok = orig_home(name=name, active_planner=active_planner)
        ctx.timer.record(f"move_to_home({name or 'default'})", "planner.plan_cspace", 0.25, 0.80, ok=ok)
        return ok

    def timed_go_to(*args, **kwargs):
        ok = orig_go_to(*args, **kwargs)
        ctx.timer.record("go_to", "planner.plan_pose", 0.40, 1.10, ok=ok)
        return ok

    def timed_go_linear(*args, **kwargs):
        ok = orig_go_linear(*args, **kwargs)
        ctx.timer.record("go_to(linear=z)", "planner.plan_pose", 0.35, 0.90, ok=ok)
        return ok

    def timed_joints(*args, **kwargs):
        ok = orig_joints(*args, **kwargs)
        ctx.timer.record("move_to_joints", "planner.plan_cspace", 0.20, 0.70, ok=ok)
        return ok

    ctx.move_to_home = timed_home
    ctx.go_to = timed_go_to
    ctx.go_linear = timed_go_linear
    ctx.move_to_joints = timed_joints

    ctx.timer.start_run("PickPlaceOrder")
    status = run_panda_tree(ctx, build_panda_pick_order_tree(ctx, hose=False))
    summary = ctx.timer.finish_run()

    assert status == Status.SUCCESS
    assert len(summary["operations"]) == 1
    op = summary["operations"][0]
    assert op["label"] == "part_a_1"
    assert op["status"] == "done"
    # GoHomeForOp (0.25) + pre-grasp go_to (0.40) + approach go_linear (0.35) + LiftToHomeWithPart (0.20) + MoveToDropZone (0.20)
    assert abs(op["plan_s"] - 1.40) < 1e-6
    joined = "\n".join(logs)
    assert "TIMING BREAKDOWN: part_a_1 (done)" in joined
    assert "RUN TIMING SUMMARY: PickPlaceOrder" in joined
    assert "planner.plan_pose" in joined
    assert "planner.plan_cspace" in joined
