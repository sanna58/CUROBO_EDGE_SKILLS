"""Atomic py_trees behaviors and geometry helpers for UR pick-and-place and bin pulling."""
import math

import numpy as np
from py_trees.common import Status
from scipy.spatial.transform import Rotation as R

from bt_common import ContextBehaviour, LogMessage, RepeatUntil
from ur_motion import Aborted, make_T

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


def safe_call(fn, *args, **kwargs):
    """A failing vision service is an ordinary failure (recover), not a robot fault."""
    try:
        return fn(*args, **kwargs)
    except Aborted:
        raise
    except Exception as e:
        print(f"[vision] {fn.__name__} failed: {e}")
        return None


# ===================================================================== base
class URBehaviour(ContextBehaviour):
    """Base leaf behavior exposing `self.ctrl` alongside `self.ctx`."""

    @property
    def ctrl(self):
        return self.ctx


# ===================================================================== common motion & gripper
def _resolve_home_name(ctrl, bb, target_key, fixed_name):
    if fixed_name is not None:
        return fixed_name
    if target_key is not None and bb.exists(target_key):
        val = getattr(bb, target_key)
        if val is not None:
            return val
    return ctrl.home_name_for_order()


class IsAtHome(URBehaviour):
    def __init__(self, ctrl, target_key=None, fixed_name=None, name="IsAtHome"):
        reads = (target_key,) if target_key else ()
        super().__init__(name, ctrl, reads=reads)
        self._target_key = target_key
        self._fixed_name = fixed_name

    def _execute(self):
        home_name = _resolve_home_name(self.ctrl, self.bb, self._target_key, self._fixed_name)
        q = self.ctrl.home_joints(home_name)
        at_home = np.abs(self.ctrl.motion.joints() - q).max() < 0.02
        self.feedback_message = f"{home_name or 'default'}: {'yes' if at_home else 'no'}"
        return Status.SUCCESS if at_home else Status.FAILURE


class MoveJHome(URBehaviour):
    def __init__(self, ctrl, target_key=None, fixed_name=None, name="MoveJHome"):
        reads = (target_key,) if target_key else ()
        super().__init__(name, ctrl, reads=reads)
        self._target_key = target_key
        self._fixed_name = fixed_name

    def _execute(self):
        home_name = _resolve_home_name(self.ctrl, self.bb, self._target_key, self._fixed_name)
        q = self.ctrl.home_joints(home_name)
        label = f"moveJ home ({home_name or 'default'})"
        self.feedback_message = label
        return Status.SUCCESS if self.ctrl.motion.move_j(q, label=label) else Status.FAILURE


class Lift(URBehaviour):
    def __init__(self, ctrl, height, name="Lift"):
        super().__init__(name, ctrl)
        self._height = height

    def _execute(self):
        h = self._height() if callable(self._height) else self._height
        self.feedback_message = f"{h:.2f} m"
        return Status.SUCCESS if self.ctrl.lift(h) else Status.FAILURE


class Settle(URBehaviour):
    def __init__(self, ctrl, seconds, name="Settle"):
        super().__init__(name, ctrl)
        self._seconds = seconds

    def _execute(self):
        s = self._seconds() if callable(self._seconds) else self._seconds
        self.feedback_message = f"{s:.2f} s"
        self.ctrl.motion.sleep(s)
        return Status.SUCCESS


class SetGripper(URBehaviour):
    def __init__(self, ctrl, closed, set_pick_status=None, name=None):
        writes = ("pick_status",) if set_pick_status is not None else ()
        super().__init__(name or ("CloseGripper" if closed else "OpenGripper"), ctrl, writes=writes)
        self._closed = closed
        self._set_pick_status = set_pick_status

    def _execute(self):
        self.ctrl.set_gripper(closed=self._closed)
        if self._set_pick_status is not None:
            self.bb.pick_status = self._set_pick_status
        self.feedback_message = "closed" if self._closed else "open"
        return Status.SUCCESS


class CheckHolding(URBehaviour):
    def __init__(self, ctrl, name="CheckHolding"):
        super().__init__(name, ctrl, writes=("pick_status",))

    def _execute(self):
        if self.ctrl.holding():
            self.feedback_message = "holding object"
            return Status.SUCCESS
        self.ctrl.set_gripper(closed=False)
        self.bb.pick_status = "grasp_failed"
        self.feedback_message = "EMPTY"
        return Status.FAILURE


class TurnWrist3(URBehaviour):
    def __init__(self, ctrl, target_rad, name="TurnWrist3"):
        super().__init__(name, ctrl)
        self._target_rad = target_rad

    def _execute(self):
        rad = self._target_rad() if callable(self._target_rad) else self._target_rad
        self.feedback_message = f"{math.degrees(rad):.0f} deg"
        return Status.SUCCESS if self.ctrl.turn_wrist3(rad) else Status.FAILURE


# ===================================================================== bin pulling behaviors
class ResetHomeOverride(URBehaviour):
    def __init__(self, ctrl, names, name="ResetHomeOverride"):
        super().__init__(name, ctrl, writes=("bin_queue", "current_part", "latched"))
        self._names = list(names)

    def _execute(self):
        self.ctrl.home_override.update(pulled_ok=False, joints=None)
        self.bb.bin_queue = [p for p in self._names if f"{p}_box" not in self.ctrl.pulled]
        self.bb.current_part = None
        self.bb.latched = False
        self.feedback_message = f"{len(self.bb.bin_queue)} bin(s) queued"
        return Status.SUCCESS


class AllBinsPulled(URBehaviour):
    def __init__(self, ctrl, name="AllBinsPulled"):
        super().__init__(name, ctrl, reads=("bin_queue",))

    def _execute(self):
        remaining = [p for p in self.bb.bin_queue if f"{p}_box" not in self.ctrl.pulled]
        done = len(remaining) == 0
        self.feedback_message = "done" if done else f"{len(remaining)} left"
        return Status.SUCCESS if done else Status.FAILURE


class SelectNextBin(URBehaviour):
    def __init__(self, ctrl, name="SelectNextBin"):
        super().__init__(name, ctrl, reads=("bin_queue",), writes=("bin_queue", "current_part", "latched"))

    def _execute(self):
        queue = list(self.bb.bin_queue)
        while queue:
            part = queue.pop(0)
            box = f"{part}_box"
            if box in self.ctrl.pulled:
                continue
            self.bb.bin_queue = queue
            self.bb.current_part = part
            self.bb.latched = False
            print(f"=== Pulling {box} ===")
            self.feedback_message = box
            return Status.SUCCESS
        self.bb.bin_queue = []
        return Status.FAILURE


class DetectBinAndLatch(URBehaviour):
    def __init__(self, ctrl, name="DetectBinAndLatch"):
        super().__init__(
            name, ctrl,
            reads=("current_part",),
            writes=("T_bin", "edge", "rot", "sweep", "unit", "hover", "unhook", "latched"),
        )

    def _execute(self):
        self.bb.latched = False
        part = self.bb.current_part
        box = f"{part}_box"
        if self.ctrl.use_vision:
            import vision_client as vision
            bin_pose = safe_call(vision.detect_bins, self.ctrl.motion.tool_T(), bin_name=part)
            if bin_pose is None:
                print(f"{box} not detected")
                self.feedback_message = f"{box} not detected"
                return Status.FAILURE
            latch = safe_call(vision.detect_latch_point, self.ctrl.motion.tool_T(), bin_name=part)
            if latch is None or "qw" not in latch:
                print("No latching point - pull cancelled")
                self.feedback_message = "no latch point"
                return Status.FAILURE
        else:
            print(f"[pull_bin] Vision Client disabled - using dummy poses for {box}")
            dummy = dict(zip(POSE_KEYS, self.ctrl.cfg["vision"]["simulated_grasp"]))
            bin_pose = dummy
            latch = dummy

        T_bin = pose_T(bin_pose)
        edge = np.array([latch["x"], latch["y"], latch["z"]], dtype=float)
        rot = R.from_quat([latch["qx"], latch["qy"], latch["qz"], latch["qw"]]) * LATCH_ROLL_FIX
        sweep = (rot * TOOL_IN_BOX.inv()).apply(SWEEP_DIR_WORLD) * SWEEP_LENGTH
        unit = sweep / np.linalg.norm(sweep)
        hover = edge + HOVER_DIR_WORLD * EDGE_Z_OFFSET
        unhook = hover + sweep + UNHOOK_OFFSET

        self.bb.T_bin = T_bin
        self.bb.edge = edge
        self.bb.rot = rot
        self.bb.sweep = sweep
        self.bb.unit = unit
        self.bb.hover = hover
        self.bb.unhook = unhook
        self.feedback_message = f"{box} detected"
        return Status.SUCCESS


class MovePreHover(URBehaviour):
    def __init__(self, ctrl, name="MovePreHover"):
        super().__init__(name, ctrl, reads=("hover", "unit", "rot"))

    def _execute(self):
        T = tool_pose(self.bb.hover + self.bb.unit * HOVER_APPROACH_DIST, self.bb.rot)
        return Status.SUCCESS if self.ctrl.motion.move_j_pose(T, label="pre-hover") else Status.FAILURE


class RunInUnderEdge(URBehaviour):
    def __init__(self, ctrl, name="RunInUnderEdge"):
        super().__init__(name, ctrl, reads=("hover", "rot"))

    def _execute(self):
        T = tool_pose(self.bb.hover, self.bb.rot)
        return Status.SUCCESS if self.ctrl.motion.move_l(T, label="run-in under the edge") else Status.FAILURE


class HookEdge(URBehaviour):
    def __init__(self, ctrl, name="HookEdge"):
        super().__init__(name, ctrl, reads=("edge", "rot"), writes=("latched",))

    def _execute(self):
        # Set before moving: a partial move may already be hooked under the bin edge.
        self.bb.latched = True
        T = tool_pose(self.bb.edge, self.bb.rot)
        return Status.SUCCESS if self.ctrl.motion.move_l(T, label="hook the edge") else Status.FAILURE


class PullBinSweep(URBehaviour):
    def __init__(self, ctrl, name="PullBinSweep"):
        super().__init__(name, ctrl, reads=("edge", "sweep", "rot", "T_bin"), writes=("T_bin",))

    def _execute(self):
        T = tool_pose(self.bb.edge + self.bb.sweep, self.bb.rot)
        if not self.ctrl.motion.move_l(T, label="pull the bin"):
            return Status.FAILURE
        self.bb.T_bin = offset(self.bb.T_bin, self.bb.sweep)
        return Status.SUCCESS


class UnhookFromBin(URBehaviour):
    def __init__(self, ctrl, name="UnhookFromBin"):
        super().__init__(name, ctrl, reads=("unhook", "rot"), writes=("latched",))

    def _execute(self):
        T = tool_pose(self.bb.unhook, self.bb.rot)
        if not self.ctrl.motion.move_l(T, label="unhook"):
            return Status.FAILURE
        self.bb.latched = False
        return Status.SUCCESS


class RetractFromBin(URBehaviour):
    def __init__(self, ctrl, name="RetractFromBin"):
        super().__init__(name, ctrl, reads=("unhook", "unit", "rot", "T_bin"), writes=("T_bin",))

    def _execute(self):
        self.bb.T_bin = self.bb.T_bin @ tool_pose(
            [0, 0, 0], R.from_euler("y", ROTATE_ANGLE_DEG, degrees=True)
        )
        T = tool_pose(self.bb.unhook + self.bb.unit * UNHOOK_RETRACT_DIST, self.bb.rot)
        return Status.SUCCESS if self.ctrl.motion.move_l(T, label="retract") else Status.FAILURE


class MoveToBinViewPose(URBehaviour):
    def __init__(self, ctrl, name="MoveToBinViewPose"):
        super().__init__(name, ctrl, reads=("T_bin", "unit"))

    def _execute(self):
        T_bin = self.bb.T_bin
        unit = self.bb.unit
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
        ok = self.ctrl.motion.move_j_pose(tool_pose(view, R_view), label="bin viewing pose")
        return Status.SUCCESS if ok else Status.FAILURE


class IsLatched(URBehaviour):
    def __init__(self, ctrl, name="IsLatched"):
        super().__init__(name, ctrl, reads=("latched",))

    def _execute(self):
        latched = self.bb.exists("latched") and bool(self.bb.latched)
        self.feedback_message = "latched" if latched else "not latched"
        return Status.SUCCESS if latched else Status.FAILURE


class RotateWrist3ToUnhook(URBehaviour):
    def __init__(self, ctrl, name="RotateWrist3ToUnhook"):
        super().__init__(name, ctrl, writes=("latched",))

    def _execute(self):
        q6 = self.ctrl.motion.joints()[5]
        delta = math.radians(UNHOOK_FLANGE_ROT_DEG)
        if q6 + delta > self.ctrl.kin.upper[5] - 0.05:
            delta = -delta
        ok = self.ctrl.turn_wrist3(q6 + delta)
        if ok:
            self.bb.latched = False
        return Status.SUCCESS if ok else Status.FAILURE


class MarkBinPulled(URBehaviour):
    def __init__(self, ctrl, name="MarkBinPulled"):
        super().__init__(name, ctrl, reads=("current_part",))

    def _execute(self):
        box = f"{self.bb.current_part}_box"
        self.ctrl.pulled.add(box)
        self.feedback_message = f"{box} pulled"
        return Status.SUCCESS


class MarkBinsPulledOk(URBehaviour):
    def __init__(self, ctrl, name="MarkBinsPulledOk"):
        super().__init__(name, ctrl)

    def _execute(self):
        self.ctrl.home_override["pulled_ok"] = True
        print("All boxes for the order are pulled")
        self.feedback_message = "all bins pulled"
        return Status.SUCCESS


# ===================================================================== pick & place behaviors
class InitOrder(URBehaviour):
    def __init__(self, ctrl, hose, name="InitOrder"):
        super().__init__(
            name, ctrl,
            writes=("hose", "n_placed", "attempts", "last_ok", "last_name",
                    "op", "oid", "part", "home_target", "grasps", "T_grasp",
                    "pick_status", "detect_attempt"),
        )
        self._hose = hose

    def _execute(self):
        if self.ctrl.home_override["pulled_ok"] and self.ctrl.home_override["joints"] is None:
            self.ctrl.home_override["joints"] = self.ctrl.motion.joints()
            print("[home] using the post-pull pose as home for this order")
        self.bb.hose = self._hose
        self.bb.n_placed = 0
        self.bb.attempts = {}
        self.bb.last_ok = True
        self.bb.last_name = next(iter(self.ctrl.ordered), None)
        self.bb.op = None
        self.bb.oid = None
        self.bb.part = None
        self.bb.home_target = None
        self.bb.grasps = []
        self.bb.T_grasp = None
        self.bb.pick_status = None
        self.bb.detect_attempt = 0
        self.feedback_message = "hose mode" if self._hose else "standard mode"
        return Status.SUCCESS


class IsOrderDone(URBehaviour):
    def __init__(self, ctrl, name="IsOrderDone"):
        super().__init__(name, ctrl)

    def _execute(self):
        if not any(v > 0 for v in self.ctrl.remaining.values()):
            self.feedback_message = "order complete"
            return Status.SUCCESS
        op = next((o for o in self.ctrl.operations if o["object_id"] not in self.ctrl.processed), None)
        if op is None:
            print("Operation list exhausted")
            self.feedback_message = "operation list exhausted"
            return Status.SUCCESS
        self.feedback_message = f"{sum(self.ctrl.remaining.values())} remaining"
        return Status.FAILURE


class SelectNextOperation(URBehaviour):
    def __init__(self, ctrl, name="SelectNextOperation"):
        super().__init__(
            name, ctrl,
            writes=("op", "oid", "part", "last_name", "home_target",
                    "grasps", "T_grasp", "pick_status", "detect_attempt"),
        )

    def _execute(self):
        op = next((o for o in self.ctrl.operations if o["object_id"] not in self.ctrl.processed), None)
        if op is None:
            return Status.FAILURE
        oid = op["object_id"]
        self.bb.op = op
        self.bb.oid = oid
        self.bb.part = f"{op['name']}_{oid}"
        self.bb.last_name = op["name"]
        self.bb.home_target = op["name"]
        self.bb.grasps = []
        self.bb.T_grasp = None
        self.bb.pick_status = "pick_failed"
        self.bb.detect_attempt = 0
        self.feedback_message = self.bb.part
        return Status.SUCCESS


class DetectGrasps(URBehaviour):
    def __init__(self, ctrl, name="DetectGrasps"):
        super().__init__(
            name, ctrl,
            reads=("op", "last_ok", "hose", "detect_attempt"),
            writes=("grasps", "detect_attempt"),
        )

    def _execute(self):
        self.ctrl.motion.check_stop()
        attempt = self.bb.detect_attempt + 1
        self.bb.detect_attempt = attempt
        op = self.bb.op
        try:
            grasps = self.ctrl.detect(op, self.bb.last_ok, self.bb.hose)
        except Aborted:
            raise
        except Exception as e:
            print(f"[detect] failed: {e}")
            grasps = []
        if grasps:
            self.bb.grasps = grasps
            print(f"=== Pick and place {op['name']}_{op['object_id']} ({len(grasps)} candidate(s)) ===")
            self.feedback_message = f"{len(grasps)} candidate(s)"
            return Status.SUCCESS
        print(f"[detect] no {op['name']} found (attempt {attempt})")
        self.feedback_message = f"none found (attempt {attempt})"
        return Status.FAILURE


class MarkOperationSkipped(URBehaviour):
    def __init__(self, ctrl, name="MarkOperationSkipped"):
        super().__init__(name, ctrl, reads=("oid", "part"))

    def _execute(self):
        self.ctrl.processed.add(self.bb.oid)
        self.feedback_message = f"skipped {self.bb.part}"
        return Status.SUCCESS


class ApproachGrasp(URBehaviour):
    def __init__(self, ctrl, name="ApproachGrasp"):
        super().__init__(
            name, ctrl,
            reads=("part", "grasps"),
            writes=("T_grasp", "pick_status"),
        )

    def _execute(self):
        self.bb.pick_status = "pick_failed"
        T_g = self.ctrl.approach_grasp(self.bb.part, self.bb.grasps)
        if T_g is None:
            self.feedback_message = "all candidates rejected"
            return Status.FAILURE
        self.bb.T_grasp = T_g
        self.feedback_message = "at grasp pose"
        return Status.SUCCESS


class RetractAndLift(URBehaviour):
    def __init__(self, ctrl, name="RetractAndLift"):
        super().__init__(name, ctrl, reads=("hose",), writes=("pick_status",))

    def _execute(self):
        m, g_cfg = self.ctrl.motion, self.ctrl.cfg["grasp"]
        retract = offset(m.tool_T(), -m.tool_T()[:3, 2] * g_cfg["approach_dist"])
        height = self.ctrl.cfg["hose"]["lift_height"] if self.bb.hose else g_cfg["lift_height"]
        if not (m.move_l(retract, label="retract along tool") and self.ctrl.lift(height)):
            print("Could not lift after grasp - the robot may be holding the part")
            self.bb.pick_status = "place_failed"
            self.feedback_message = "lift failed"
            return Status.FAILURE
        self.feedback_message = f"lifted {height:.2f} m"
        return Status.SUCCESS


class IsHoseMode(URBehaviour):
    def __init__(self, ctrl, name="IsHoseMode"):
        super().__init__(name, ctrl, reads=("hose",))

    def _execute(self):
        return Status.SUCCESS if self.bb.hose else Status.FAILURE


class VerifyHoseGrasp(URBehaviour):
    def __init__(self, ctrl, name="VerifyHoseGrasp"):
        super().__init__(name, ctrl, writes=("pick_status",))

    def _execute(self):
        if not self.ctrl.use_vision:
            print("[hose] Vision Client disabled - assuming grasp accepted")
            self.feedback_message = "simulated accept"
            return Status.SUCCESS
        accepted = False
        try:
            import vision_client as vision
            accepted, _, _ = vision.get_hose_cuboids(self.ctrl.motion.tool_T())
        except Aborted:
            raise
        except Exception as e:
            print(f"[hose] get_hose_cuboids failed: {e}")
        if not accepted:
            print("[hose] grasp not accepted - dropping it from the current position")
            self.ctrl.set_gripper(closed=False)
            self.bb.pick_status = "grasp_failed"
            self.feedback_message = "rejected"
            return Status.FAILURE
        self.feedback_message = "accepted"
        return Status.SUCCESS


class MoveToDropZone(URBehaviour):
    def __init__(self, ctrl, name="MoveToDropZone"):
        super().__init__(name, ctrl)

    def _execute(self):
        row = self.ctrl.cfg["home_positions"].get("drop_zone")
        if row is None:
            print("No 'drop_zone' in the config")
            self.feedback_message = "no drop_zone in config"
            return Status.FAILURE
        if not self.ctrl.motion.move_j(np.radians(row[:6]), label="moveJ to drop zone"):
            print("Place move refused")
            self.feedback_message = "move refused"
            return Status.FAILURE
        self.feedback_message = "at drop zone"
        return Status.SUCCESS


class DropBackAbovePick(URBehaviour):
    def __init__(self, ctrl, name="DropBackAbovePick"):
        super().__init__(name, ctrl, reads=("part", "T_grasp"), writes=("pick_status",))

    def _execute(self):
        above = offset(self.bb.T_grasp, [0, 0, self.ctrl.cfg["grasp"]["bin_drop_height"]])
        if not self.ctrl.motion.move_j_pose(above, label="above pick pose"):
            self.bb.pick_status = "place_failed"
            self.feedback_message = "drop-back move failed"
            return Status.FAILURE
        self.ctrl.set_gripper(closed=False)
        print(f"[drop-back] {self.bb.part} released above the pick pose")
        self.bb.pick_status = "grasp_failed"
        self.feedback_message = "released above pick"
        return Status.SUCCESS


class HandlePickOutcome(URBehaviour):
    def __init__(self, ctrl, name="HandlePickOutcome"):
        super().__init__(
            name, ctrl,
            reads=("op", "oid", "part", "pick_status", "attempts", "n_placed"),
            writes=("last_ok", "attempts", "n_placed"),
        )

    def _execute(self):
        status = self.bb.pick_status
        op = self.bb.op
        oid = self.bb.oid
        part = self.bb.part
        self.bb.last_ok = status != "pick_failed"

        if status == "grasp_failed":
            attempts = dict(self.bb.attempts)
            attempts[oid] = attempts.get(oid, 0) + 1
            self.bb.attempts = attempts
            max_retries = self.ctrl.cfg["grasp"]["max_retries"]
            print(f"Grasp failed (attempt {attempts[oid]}/{max_retries})")
            if attempts[oid] >= max_retries:
                self.ctrl.processed.add(oid)
            self.feedback_message = f"grasp_failed ({attempts[oid]}/{max_retries})"
            return Status.SUCCESS

        if status == "place_failed":
            print(f"Stopping: the robot may still be holding {part}")
            self.feedback_message = "place_failed - stopping"
            return Status.FAILURE

        self.ctrl.processed.add(oid)
        if status == "done":
            self.bb.n_placed = self.bb.n_placed + 1
            self.ctrl.remaining[op["name"]] -= 1
            self.ctrl._on_order_change()
            self.feedback_message = f"placed ({self.bb.n_placed})"
            return Status.SUCCESS

        self.feedback_message = f"{status}"
        return Status.SUCCESS


class ReportOrderResult(URBehaviour):
    def __init__(self, ctrl, name="ReportOrderResult"):
        super().__init__(name, ctrl, reads=("n_placed",))

    def _execute(self):
        n = self.bb.n_placed
        complete = not any(self.ctrl.remaining.values())
        print(f"Finished: {n} part(s) placed")
        print("Order complete" if complete else "Order NOT complete")
        self.feedback_message = f"{n} placed ({'complete' if complete else 'incomplete'})"
        return Status.SUCCESS
