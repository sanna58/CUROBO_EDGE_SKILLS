"""Atomic py_trees behaviors for pick_place_panda.py (cuRobo + UR + WARA DB)."""
import math
import time

import numpy as np
from py_trees.common import Status
from scipy.spatial.transform import Rotation as R

from bt_common import ContextBehaviour as PandaBehaviour
from bt_common import LogMessage, RepeatUntil


# ===================================================================== common motion
class MoveToHome(PandaBehaviour):
    def __init__(self, ctx, target_key=None, fixed_name=None, use_bin_pull_planner=False, name="MoveToHome"):
        reads = (target_key,) if target_key else ()
        super().__init__(name, ctx, reads=reads)
        self._target_key = target_key
        self._fixed_name = fixed_name
        self._use_bin_pull_planner = use_bin_pull_planner

    def _execute(self):
        home_name = self._fixed_name
        if home_name is None and self._target_key is not None and self.bb.exists(self._target_key):
            home_name = getattr(self.bb, self._target_key)
        active_planner = self.ctx.bin_pull_planner if self._use_bin_pull_planner else None
        ok = self.ctx.move_to_home(name=home_name, active_planner=active_planner)
        self.feedback_message = f"{home_name or 'order-home'}: {'ok' if ok else 'failed'}"
        return Status.SUCCESS if ok else Status.FAILURE


# ===================================================================== bin pulling behaviors
class ResetPullHomeOverride(PandaBehaviour):
    def __init__(self, ctx, part_names, name="ResetPullHomeOverride"):
        super().__init__(name, ctx, writes=("bin_queue", "current_part", "current_box", "latched"))
        self._part_names = list(part_names)

    def _execute(self):
        self.ctx.order_home_override["pulled_ok"] = False
        self.ctx.order_home_override["joints"] = None
        self.bb.bin_queue = list(self._part_names)
        self.bb.current_part = None
        self.bb.current_box = None
        self.bb.latched = False
        self.feedback_message = f"{len(self.bb.bin_queue)} bin(s) queued"
        return Status.SUCCESS


class AllBinsPulled(PandaBehaviour):
    def __init__(self, ctx, name="AllBinsPulled"):
        super().__init__(name, ctx, reads=("bin_queue",))

    def _execute(self):
        remaining = [p for p in self.bb.bin_queue if self.ctx.box_for(p) not in self.ctx.pulled_boxes]
        done = len(remaining) == 0
        self.feedback_message = "done" if done else f"{len(remaining)} left"
        return Status.SUCCESS if done else Status.FAILURE


class SelectNextBin(PandaBehaviour):
    def __init__(self, ctx, name="SelectNextBin"):
        super().__init__(
            name, ctx,
            reads=("bin_queue",),
            writes=("bin_queue", "current_part", "current_box", "latched"),
        )

    def _execute(self):
        queue = list(self.bb.bin_queue)
        while queue:
            pn = queue.pop(0)
            box = self.ctx.box_for(pn)
            if box in self.ctx.pulled_boxes:
                print(f"{box} already pulled")
                continue
            self.bb.bin_queue = queue
            self.bb.current_part = pn
            self.bb.current_box = box
            self.bb.latched = False
            timer = getattr(self.ctx, "timer", None)
            if timer is not None:
                timer.start_operation(f"pull:{box}")
            print(f"=== Pulling {box} ===")
            self.feedback_message = box
            return Status.SUCCESS
        self.bb.bin_queue = []
        return Status.FAILURE


class DetectAndAddBin(PandaBehaviour):
    def __init__(self, ctx, name="DetectAndAddBin"):
        super().__init__(name, ctx, reads=("current_part", "current_box"), writes=("latched",))

    def _execute(self):
        self.bb.latched = False
        pn = self.bb.current_part
        box_name = self.bb.current_box
        try:
            bin_pose = self.ctx.detect_bins(self.ctx.current_tool_T(), bin_name=pn)
        except Exception as e:
            print(f"[pull_bin] {box_name} failed: {e}")
            self.feedback_message = f"detect error: {e}"
            return Status.FAILURE
        if bin_pose is None:
            print(f"{box_name} not detected")
            self.feedback_message = f"{box_name} not detected"
            return Status.FAILURE
        if self.ctx.add_or_move_part(box_name, bin_pose, instance_name=box_name) is None:
            self.feedback_message = "add_or_move_part failed"
            return Status.FAILURE
        self.ctx.snap_rack_to_bin(bin_pose)
        self.ctx.update_obstacles()
        if self.ctx.obstacle_frames.get(box_name) is None:
            print(f"'{box_name}' was not created")
            self.feedback_message = "frame missing"
            return Status.FAILURE
        self.feedback_message = f"{box_name} placed"
        return Status.SUCCESS


class DetectLatchAndComputeSweep(PandaBehaviour):
    def __init__(self, ctx, name="DetectLatchAndComputeSweep"):
        super().__init__(
            name, ctx,
            reads=("current_part",),
            writes=("edge", "R_tool", "tool_quat", "hover", "sweep_unit", "sweep_vec"),
        )

    def _execute(self):
        pn = self.bb.current_part
        try:
            latch = self.ctx.detect_latch_point(self.ctx.current_tool_T(), bin_name=pn)
        except Exception as e:
            print(f"[latch] failed: {e}")
            latch = None
        if latch is None or "qw" not in latch:
            print("No latching point - pull cancelled")
            self.feedback_message = "no latch point"
            return Status.FAILURE

        edge = np.array([latch["x"], latch["y"], latch["z"]], dtype=float)
        R_tool = R.from_quat([latch["qx"], latch["qy"], latch["qz"], latch["qw"]]) * self.ctx.LATCH_ROLL_FIX
        qx, qy, qz, qw = R_tool.as_quat()
        tool_quat = [qw, qx, qy, qz]

        hover = edge + self.ctx.HOVER_DIR_WORLD * self.ctx.EDGE_Z_OFFSET
        tcp_z_horiz = R_tool.apply([0.0, 0.0, 1.0])
        tcp_z_horiz[2] = 0.0
        tcp_z_horiz /= np.linalg.norm(tcp_z_horiz)
        to_base_horiz = np.array([-edge[0], -edge[1], 0.0], dtype=float)
        sweep_unit = tcp_z_horiz if np.dot(tcp_z_horiz, to_base_horiz) >= 0.0 else -tcp_z_horiz
        sweep_vec = sweep_unit * self.ctx.SWEEP_LENGTH

        self.bb.edge = edge
        self.bb.R_tool = R_tool
        self.bb.tool_quat = tool_quat
        self.bb.hover = hover
        self.bb.sweep_unit = sweep_unit
        self.bb.sweep_vec = sweep_vec
        self.feedback_message = "latch ready"
        return Status.SUCCESS


class MovePreHover(PandaBehaviour):
    def __init__(self, ctx, name="MovePreHover"):
        super().__init__(name, ctx, reads=("hover", "sweep_unit", "tool_quat"))

    def _execute(self):
        pre_hover = self.bb.hover + self.bb.sweep_unit * self.ctx.HOVER_APPROACH_DIST
        ok = self.ctx.go_to(pre_hover, self.bb.tool_quat, active_planner=self.ctx.bin_pull_planner)
        return Status.SUCCESS if ok else Status.FAILURE


class RunInUnderEdge(PandaBehaviour):
    def __init__(self, ctx, name="RunInUnderEdge"):
        super().__init__(name, ctx, reads=("hover", "R_tool", "tool_quat"))

    def _execute(self):
        ok = self.ctx.go_linear(
            self.bb.hover, self.bb.R_tool, self.bb.tool_quat, active_planner=self.ctx.bin_pull_planner
        )
        return Status.SUCCESS if ok else Status.FAILURE


class HookBinEdge(PandaBehaviour):
    def __init__(self, ctx, name="HookBinEdge"):
        super().__init__(name, ctx, reads=("edge", "tool_quat"), writes=("latched",))

    def _execute(self):
        ok = self.ctx.go_to(self.bb.edge, self.bb.tool_quat, active_planner=self.ctx.bin_pull_planner)
        if not ok:
            return Status.FAILURE
        self.bb.latched = True
        self.feedback_message = "latched"
        return Status.SUCCESS


class AttachAndPullBin(PandaBehaviour):
    def __init__(self, ctx, name="AttachAndPullBin"):
        super().__init__(
            name, ctx,
            reads=("current_box", "edge", "sweep_vec", "R_tool", "tool_quat"),
        )

    def _execute(self):
        box_name = self.bb.current_box
        T_rel = self.ctx.attach_box(box_name)
        ok = self.ctx.go_linear(
            self.bb.edge + self.bb.sweep_vec,
            self.bb.R_tool,
            self.bb.tool_quat,
            attach=(box_name, T_rel),
            active_planner=self.ctx.bin_pull_planner,
        )
        if not ok:
            return Status.FAILURE
        self.ctx.clear_attached_spheres()
        self.ctx.set_attached_idx(None)
        self.ctx.sync_part_colliders(box_name)
        self.ctx.set_part_collision_enabled(box_name, False)
        self.feedback_message = f"{box_name} pulled"
        return Status.SUCCESS


class UnhookFromBin(PandaBehaviour):
    def __init__(self, ctx, name="UnhookFromBin"):
        super().__init__(
            name, ctx,
            reads=("hover", "sweep_vec", "R_tool", "tool_quat"),
            writes=("latched",),
        )

    def _execute(self):
        target = self.bb.hover + self.bb.sweep_vec + self.ctx.UNHOOK_OFFSET
        ok = self.ctx.go_linear(
            target, self.bb.R_tool, self.bb.tool_quat, active_planner=self.ctx.bin_pull_planner
        )
        if not ok:
            return Status.FAILURE
        self.bb.latched = False
        self.feedback_message = "unhooked"
        return Status.SUCCESS


class RotateAndRetractFromBin(PandaBehaviour):
    def __init__(self, ctx, name="RotateAndRetractFromBin"):
        super().__init__(
            name, ctx,
            reads=("current_box", "hover", "sweep_vec", "sweep_unit", "R_tool", "tool_quat"),
        )

    def _execute(self):
        box_name = self.bb.current_box
        self.ctx.rotate_part_about_axis(box_name, "y", self.ctx.ROTATE_ANGLE_DEG)
        unhook_pos = self.bb.hover + self.bb.sweep_vec + self.ctx.UNHOOK_OFFSET
        ok = self.ctx.go_linear(
            unhook_pos + self.bb.sweep_unit * self.ctx.UNHOOK_RETRACT_DIST,
            self.bb.R_tool,
            self.bb.tool_quat,
            active_planner=self.ctx.bin_pull_planner,
        )
        if not ok:
            return Status.FAILURE
        self.ctx.set_part_collision_enabled(box_name, True)
        return Status.SUCCESS


class MoveToBinViewPose(PandaBehaviour):
    def __init__(self, ctx, name="MoveToBinViewPose"):
        super().__init__(name, ctx, reads=("current_box", "sweep_unit"))

    def _execute(self):
        box_name = self.bb.current_box
        sweep_unit = self.bb.sweep_unit
        bin_frame = self.ctx.obstacle_frames[box_name]
        bin_center = np.array(bin_frame.position, dtype=float)
        bw, bx, by, bz = bin_frame.wxyz
        R_bin_now = R.from_quat([bx, by, bz, bw])
        bin_up = R_bin_now.apply([0.0, 0.0, 1.0])
        if bin_up[2] < 0.0:
            bin_up = -bin_up
        bin_up /= np.linalg.norm(bin_up)

        z_axis = -bin_up
        y_axis = sweep_unit - np.dot(sweep_unit, z_axis) * z_axis
        y_axis /= np.linalg.norm(y_axis)
        to_base = y_axis if np.dot(y_axis, -bin_center) >= 0.0 else -y_axis
        view_pos = (
            bin_center
            + bin_up * self.ctx.BIN_VIEW_Z_OFFSET
            + to_base * self.ctx.BIN_VIEW_BACK_OFFSET
        )
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        R_view = R.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))
        if self.ctx.BIN_VIEW_ROLL_DEG != 0.0:
            R_view = R_view * R.from_euler("z", self.ctx.BIN_VIEW_ROLL_DEG, degrees=True)
        qx, qy, qz, qw = R_view.as_quat()
        view_quat = [qw, qx, qy, qz]

        if not self.ctx.go_to(view_pos, view_quat):
            print(f"[pull_bin] could not reach bin viewing pose for {box_name}")
            return Status.FAILURE
        return Status.SUCCESS


class RecoverFromFailedBinPull(PandaBehaviour):
    """Run latched-wrist unhook + go-home recovery only when still moving (not e-stopped)."""

    def __init__(self, ctx, name="RecoverFromFailedBinPull"):
        super().__init__(name, ctx, reads=("current_box", "latched"), writes=("latched",))

    def _execute(self):
        if not self.ctx.is_moving():
            self.feedback_message = "skipped (stopped)"
            return Status.FAILURE
        latched = self.bb.exists("latched") and bool(self.bb.latched)
        box_name = self.bb.current_box
        if latched:
            self.ctx.clear_attached_spheres()
            self.ctx.set_attached_idx(None)
            self.ctx.rotate_flange_deg(self.ctx.UNHOOK_FLANGE_ROT_DEG)
        if not self.ctx.move_to_home():
            print("Could not reach home")
        if latched:
            self.ctx.set_part_collision_enabled(box_name, True)
            self.bb.latched = False
        timer = getattr(self.ctx, "timer", None)
        if timer is not None:
            timer.finish_operation("failed")
        self.feedback_message = "recovered (latched)" if latched else "recovered"
        return Status.FAILURE


class MarkBinPulled(PandaBehaviour):
    def __init__(self, ctx, name="MarkBinPulled"):
        super().__init__(name, ctx, reads=("current_box",))

    def _execute(self):
        box = self.bb.current_box
        self.ctx.pulled_boxes.add(box)
        timer = getattr(self.ctx, "timer", None)
        if timer is not None:
            timer.finish_operation("pulled")
        self.feedback_message = f"{box} pulled"
        return Status.SUCCESS


class MarkBinsPulledOk(PandaBehaviour):
    def __init__(self, ctx, name="MarkBinsPulledOk"):
        super().__init__(name, ctx)

    def _execute(self):
        self.ctx.order_home_override["pulled_ok"] = True
        print("All boxes for the order are pulled")
        self.feedback_message = "all bins pulled"
        return Status.SUCCESS


# ===================================================================== pick & place behaviors
class InitPickOrder(PandaBehaviour):
    def __init__(self, ctx, hose, name="InitPickOrder"):
        super().__init__(
            name, ctx,
            writes=(
                "hose", "n_placed", "last_part_name", "grasp_attempts", "last_pick_ok",
                "op", "oid", "part", "home_target", "grasps", "cuboid", "bin_pose",
                "detect_attempt", "part_cols", "g_pos", "tool_quat", "contact_hit",
                "T_rel", "pick_status", "hose_cuboids",
            ),
        )
        self._hose = hose

    def _execute(self):
        if self.ctx.order_home_override["pulled_ok"] and self.ctx.order_home_override["joints"] is None:
            joints = self.ctx.capture_current_ur_joints_with_gripper()
            self.ctx.order_home_override["joints"] = joints
            print(
                f"[home] using current post-pull pose as home for this order: "
                f"{[round(math.degrees(v), 1) for v in joints[:6]]} deg"
            )
        self.bb.hose = self._hose
        self.bb.n_placed = 0
        self.bb.last_part_name = next(iter(self.ctx.order_ordered), None)
        self.bb.grasp_attempts = {}
        self.bb.last_pick_ok = True
        self.bb.op = None
        self.bb.oid = None
        self.bb.part = None
        self.bb.home_target = None
        self.bb.grasps = []
        self.bb.cuboid = None
        self.bb.bin_pose = None
        self.bb.detect_attempt = 0
        self.bb.part_cols = []
        self.bb.g_pos = None
        self.bb.tool_quat = None
        self.bb.contact_hit = False
        self.bb.T_rel = None
        self.bb.pick_status = None
        self.bb.hose_cuboids = []
        self.feedback_message = "hose mode" if self._hose else "standard mode"
        return Status.SUCCESS


class IsPickOrderDone(PandaBehaviour):
    def __init__(self, ctx, name="IsPickOrderDone"):
        super().__init__(name, ctx)

    def _execute(self):
        if not self.ctx.is_moving() or not self.ctx.order_active():
            self.feedback_message = "order inactive/stopped"
            return Status.SUCCESS
        if self.ctx.next_pending_vision_row() is None:
            print("Operation list exhausted")
            self.feedback_message = "operation list exhausted"
            return Status.SUCCESS
        self.feedback_message = "operations remaining"
        return Status.FAILURE


class SelectNextOperation(PandaBehaviour):
    def __init__(self, ctx, name="SelectNextOperation"):
        super().__init__(
            name, ctx,
            writes=(
                "op", "oid", "part", "last_part_name", "home_target",
                "grasps", "cuboid", "bin_pose", "detect_attempt",
                "part_cols", "g_pos", "tool_quat", "contact_hit",
                "T_rel", "pick_status", "hose_cuboids",
            ),
        )

    def _execute(self):
        op = self.ctx.next_pending_vision_row()
        if op is None:
            return Status.FAILURE
        oid = op["object_id"]
        self.bb.op = op
        self.bb.oid = oid
        self.bb.part = f"{op['name']}_{oid}"
        self.bb.last_part_name = op["name"]
        self.bb.home_target = op["name"]
        self.bb.grasps = []
        self.bb.cuboid = None
        self.bb.bin_pose = None
        self.bb.detect_attempt = 0
        self.bb.part_cols = []
        self.bb.g_pos = None
        self.bb.tool_quat = None
        self.bb.contact_hit = False
        self.bb.T_rel = None
        self.bb.pick_status = "pick_failed"
        self.bb.hose_cuboids = []
        timer = getattr(self.ctx, "timer", None)
        if timer is not None:
            timer.start_operation(self.bb.part)
        self.feedback_message = self.bb.part
        return Status.SUCCESS


class DetectPartAndBin(PandaBehaviour):
    def __init__(self, ctx, name="DetectPartAndBin"):
        super().__init__(
            name, ctx,
            reads=("op", "last_pick_ok", "hose", "detect_attempt"),
            writes=("grasps", "cuboid", "bin_pose", "detect_attempt"),
        )

    def _execute(self):
        attempt = self.bb.detect_attempt + 1
        self.bb.detect_attempt = attempt
        op = self.bb.op
        try:
            grasps, cuboid, b = self.ctx.run_detection(
                op, success=self.bb.last_pick_ok, hose=self.bb.hose
            )
            if b is not None:
                self.bb.bin_pose = b
        except Exception as e:
            print(f"[detect] failed: {e}")
            grasps, cuboid = [], None
        if grasps and cuboid is not None:
            self.bb.grasps = grasps
            self.bb.cuboid = cuboid
            self.feedback_message = f"{len(grasps)} candidate(s)"
            return Status.SUCCESS
        print(f"[detect] no {op['name']} found (attempt {attempt}/{self.ctx.DETECT_RETRIES})")
        self.feedback_message = f"none (attempt {attempt}/{self.ctx.DETECT_RETRIES})"
        return Status.FAILURE


class SnapBinToDetectedPose(PandaBehaviour):
    def __init__(self, ctx, name="SnapBinToDetectedPose"):
        super().__init__(name, ctx, reads=("op", "bin_pose"))

    def _execute(self):
        bin_pose = self.bb.bin_pose
        if bin_pose is None:
            self.feedback_message = "no bin pose"
            return Status.SUCCESS
        bin_name = self.ctx.box_for(self.bb.op["name"])
        if self.ctx.add_or_move_part(bin_name, bin_pose, instance_name=bin_name) is not None:
            self.ctx.update_obstacles()
            print(f"[bin] {bin_name} snapped to {[round(bin_pose[k], 3) for k in ('x', 'y', 'z')]}")
            self.feedback_message = f"snapped {bin_name}"
        else:
            print(f"[bin] could not add {bin_name} - continuing without it")
            self.feedback_message = f"could not add {bin_name}"
        return Status.SUCCESS


class HasDetectedGraspsAndCuboid(PandaBehaviour):
    def __init__(self, ctx, name="HasDetectedGraspsAndCuboid"):
        super().__init__(name, ctx, reads=("grasps", "cuboid", "part"))

    def _execute(self):
        ok = bool(self.bb.grasps) and self.bb.cuboid is not None
        if ok:
            print(f"=== Pick and place {self.bb.part} ({len(self.bb.grasps)} grasp candidate(s)) ===")
        self.feedback_message = "detected" if ok else "missing"
        return Status.SUCCESS if ok else Status.FAILURE


class MarkOperationSkipped(PandaBehaviour):
    def __init__(self, ctx, name="MarkOperationSkipped"):
        super().__init__(name, ctx, reads=("op", "oid"))

    def _execute(self):
        print(f"Skipping operation {self.bb.oid} ({self.bb.op['name']}): not detected")
        self.ctx.processed_ids.add(self.bb.oid)
        timer = getattr(self.ctx, "timer", None)
        if timer is not None:
            timer.finish_operation("skipped")
        self.feedback_message = f"skipped {self.bb.oid}"
        return Status.SUCCESS


class ApproachGraspCandidate(PandaBehaviour):
    def __init__(self, ctx, name="ApproachGraspCandidate"):
        super().__init__(
            name, ctx,
            reads=("op", "oid", "grasps", "cuboid"),
            writes=("part", "part_cols", "g_pos", "tool_quat", "contact_hit", "pick_status"),
        )

    def _execute(self):
        APPROACH_DIST = 0.10
        oid = self.bb.oid
        grasps = self.bb.grasps
        cuboid = self.bb.cuboid

        self.ctx.update_obstacles()
        self.ctx.sync_robot_state()

        part = None
        part_cols = []
        g_pos = None
        tool_quat = None
        contact_hit = False

        for rank, grasp in enumerate(grasps, start=1):
            self.ctx.vision_update(oid, {k: float(grasp[k]) for k in self.ctx.POSE_KEYS})
            v = self.ctx.get_vision_row(oid)
            if v is None or not self.ctx.has_pose(v):
                print(f"[grasp] candidate {rank}: pose not stored correctly - skipping")
                continue
            part = self.ctx.add_vision_part(v, cuboid)
            if part is None:
                continue

            part_cols = self.ctx.get_part_collision_names(part)
            self.ctx.set_part_collision_enabled(part, False)

            frame = self.ctx.obstacle_frames[part]
            g_pos = np.array(frame.position, dtype=float)
            w, x, y, z = frame.wxyz
            R_tool = R.from_quat([x, y, z, w])
            tool_quat = [w, x, y, z]
            tool_z = R_tool.apply([0, 0, 1])
            pre_pos = g_pos - tool_z * APPROACH_DIST

            pre_js = self.ctx.grasp_joints_for(part) if rank == 1 else None
            ok = self.ctx.move_to_joints(pre_js) if pre_js is not None else self.ctx.go_to(pre_pos, tool_quat)

            contact_hit = False
            if ok:
                fg = None
                if self.ctx.is_real_robot():
                    self.ctx.open_gripper()
                    time.sleep(0.3)
                    self.ctx.zero_ft_sensor()
                    fg = {"baseline": self.ctx.read_force_baseline(), "dir": tool_z}
                self.ctx.contact["hit"] = False
                ok = self.ctx.go_linear(
                    g_pos, R_tool, tool_quat, force_guard=fg, speed_mps=self.ctx.APPROACH_SPEED_MPS
                )
                contact_hit = self.ctx.contact["hit"]

            if ok:
                print(f"[grasp] candidate {rank}/{len(grasps)} is reachable")
                self.bb.part = part
                self.bb.part_cols = part_cols
                self.bb.g_pos = g_pos
                self.bb.tool_quat = tool_quat
                self.bb.contact_hit = contact_hit
                self.feedback_message = f"candidate {rank}/{len(grasps)}"
                return Status.SUCCESS

            if self.ctx.stopped():
                self.ctx.remove_part(part)
                self.bb.pick_status = "aborted"
                self.feedback_message = "aborted"
                return Status.FAILURE

            print(
                f"[grasp] candidate {rank}/{len(grasps)} failed to plan"
                + (" - trying next" if rank < len(grasps) else "")
            )
            self.ctx.remove_part(part)
            part = None

        print(f"All {len(grasps)} grasp candidate(s) failed for operation {oid}")
        self.bb.pick_status = "pick_failed"
        self.feedback_message = "all candidates failed"
        return Status.FAILURE


class CloseGripperAndComputeRel(PandaBehaviour):
    def __init__(self, ctx, name="CloseGripperAndComputeRel"):
        super().__init__(
            name, ctx,
            reads=("part", "contact_hit", "hose"),
            writes=("T_rel",),
        )

    def _execute(self):
        if self.ctx.is_real_robot():
            self.ctx.close_gripper()

        part = self.bb.part
        frame = self.ctx.obstacle_frames[part]
        if self.bb.contact_hit and not self.bb.hose:
            T_now = self.ctx.current_tool_T(sync=False)
            q = R.from_matrix(T_now[:3, :3]).as_quat()
            frame.position = tuple(T_now[:3, 3])
            frame.wxyz = (q[3], q[0], q[1], q[2])
            self.ctx.sync_part_colliders(part)

        self.ctx.sync_robot_state()
        T_tool = self.ctx.current_tool_T(sync=False)
        T_part = self.ctx.make_T(np.array(frame.position), np.array(frame.wxyz))
        self.bb.T_rel = np.linalg.inv(T_tool) @ T_part
        self.feedback_message = "closed & anchored"
        return Status.SUCCESS


class LiftToHomeWithPart(PandaBehaviour):
    def __init__(self, ctx, name="LiftToHomeWithPart"):
        super().__init__(
            name, ctx,
            reads=("op", "part", "part_cols", "T_rel", "hose"),
            writes=("pick_status",),
        )

    def _execute(self):
        part = self.bb.part
        part_cols = self.bb.part_cols
        T_rel = self.bb.T_rel
        q_home = self.ctx.home_joints_for(self.bb.op["name"])

        if self.bb.hose:
            self.ctx.attach_part_spheres(part, part_cols)
            lift_ok = self.ctx.move_to_joints(q_home, attach=(part, T_rel))
            self.ctx.detach_part_spheres(part_cols)
            self.ctx.set_part_collision_enabled(part, False)
        else:
            lift_ok = self.ctx.move_to_joints(q_home, attach=(part, T_rel))

        if not lift_ok:
            self.ctx.remove_part(part)
            self.bb.pick_status = "aborted" if self.ctx.stopped() else "pick_failed"
            self.feedback_message = self.bb.pick_status
            return Status.FAILURE
        self.feedback_message = "at home"
        return Status.SUCCESS


class VerifyGripperHolding(PandaBehaviour):
    def __init__(self, ctx, name="VerifyGripperHolding"):
        super().__init__(name, ctx, reads=("part",), writes=("pick_status",))

    def _execute(self):
        if self.ctx.is_real_robot() and not self.ctx.is_gripper_holding():
            self.ctx.open_gripper()
            self.ctx.remove_part(self.bb.part)
            self.bb.pick_status = "grasp_failed"
            self.feedback_message = "EMPTY"
            return Status.FAILURE
        self.feedback_message = "holding"
        return Status.SUCCESS


class IsHoseMode(PandaBehaviour):
    def __init__(self, ctx, name="IsHoseMode"):
        super().__init__(name, ctx, reads=("hose",))

    def _execute(self):
        return Status.SUCCESS if self.bb.hose else Status.FAILURE


class SetWrist3ForHose(PandaBehaviour):
    def __init__(self, ctx, name="SetWrist3ForHose"):
        super().__init__(name, ctx, reads=("part", "T_rel"), writes=("pick_status",))

    def _execute(self):
        ok = self.ctx.set_wrist3_deg(
            self.ctx.HOSE_WRIST3_TARGET_DEG, attach=(self.bb.part, self.bb.T_rel)
        )
        if not ok:
            self.bb.pick_status = "aborted"
            return Status.FAILURE
        return Status.SUCCESS


class VerifyAndReplaceHoseCuboids(PandaBehaviour):
    def __init__(self, ctx, name="VerifyAndReplaceHoseCuboids"):
        super().__init__(
            name, ctx,
            reads=("part", "T_rel"),
            writes=("part_cols", "T_rel", "pick_status", "hose_cuboids"),
        )

    def _execute(self):
        self.ctx.sync_robot_state()
        T_base_tcp = self.ctx.current_tool_T(sync=False)
        hose_accepted = False
        hose_cuboids = []
        try:
            hose_accepted, hose_cuboids, _ = self.ctx.get_hose_cuboids(T_base_tcp)
        except Exception as e:
            print(f"[hose] get_hose_cuboids failed: {e}")

        part = self.bb.part
        T_rel = self.bb.T_rel

        if not hose_accepted:
            drop_pos = T_base_tcp[:3, 3] - np.array([0.0, 0.0, self.ctx.HOSE_REJECT_DROP_DIST])
            R_cur = R.from_matrix(T_base_tcp[:3, :3])
            qx, qy, qz, qw = R_cur.as_quat()
            cur_quat = [qw, qx, qy, qz]
            print(
                f"[hose] grasp not accepted - moving vertically down "
                f"{self.ctx.HOSE_REJECT_DROP_DIST:.2f} m to drop {part}"
            )
            if not self.ctx.go_linear(drop_pos, R_cur, cur_quat, attach=(part, T_rel)):
                if self.ctx.stopped():
                    self.ctx.remove_part(part)
                    self.bb.pick_status = "aborted"
                    return Status.FAILURE
                print("[hose] could not move down before dropping - releasing from current position")
            else:
                self.ctx.sync_robot_state()
                T_drop = self.ctx.current_tool_T(sync=False)
                p_drop = T_drop[:3, 3]
                R_drop = R.from_matrix(T_drop[:3, :3])
                rotated = False
                for deg in (90.0, -90.0):
                    R_rot = R_drop * R.from_euler("z", deg, degrees=True)
                    rqx, rqy, rqz, rqw = R_rot.as_quat()
                    if self.ctx.go_to(p_drop, [rqw, rqx, rqy, rqz], attach=(part, T_rel)):
                        print(f"[hose] rotated end-effector by {deg:+.0f} deg before dropping")
                        rotated = True
                        break
                    if self.ctx.stopped():
                        self.ctx.remove_part(part)
                        self.bb.pick_status = "aborted"
                        return Status.FAILURE
                if not rotated:
                    print("[hose] could not rotate +/-90 deg at drop pose - releasing as is")
            if self.ctx.is_real_robot():
                self.ctx.open_gripper()
            self.ctx.remove_part(part)
            self.bb.pick_status = "grasp_failed"
            self.feedback_message = "hose rejected"
            return Status.FAILURE

        if hose_cuboids:
            self.ctx.replace_part_with_cuboids(part, hose_cuboids, T_base_tcp)
            self.bb.part_cols = self.ctx.get_part_collision_names(part)
            self.bb.T_rel = np.eye(4)
            self.bb.hose_cuboids = hose_cuboids
            print(f"[hose] spawned {len(hose_cuboids)} hose cuboid(s) attached to TCP")
        self.feedback_message = f"accepted ({len(hose_cuboids)} cuboids)"
        return Status.SUCCESS


class CheckStillMovingBeforePlace(PandaBehaviour):
    def __init__(self, ctx, name="CheckStillMovingBeforePlace"):
        super().__init__(name, ctx, writes=("pick_status",))

    def _execute(self):
        if not self.ctx.is_moving():
            self.bb.pick_status = "place_failed"
            return Status.FAILURE
        if self.ctx.stopped():
            self.bb.pick_status = "aborted"
            return Status.FAILURE
        return Status.SUCCESS


class AttachPartSpheres(PandaBehaviour):
    def __init__(self, ctx, name="AttachPartSpheres"):
        super().__init__(name, ctx, reads=("part", "part_cols"))

    def _execute(self):
        self.ctx.attach_part_spheres(self.bb.part, self.bb.part_cols)
        self.feedback_message = "attached"
        return Status.SUCCESS


class MoveToDropZone(PandaBehaviour):
    def __init__(self, ctx, name="MoveToDropZone"):
        super().__init__(
            name, ctx,
            reads=("part", "part_cols", "T_rel"),
            writes=("pick_status",),
        )

    def _execute(self):
        q_drop = self.ctx.drop_joints()
        if q_drop is None:
            print("No drop_zone joints stored - cannot place")
            self.ctx.detach_part_spheres(self.bb.part_cols)
            self.feedback_message = "no drop_zone"
            return Status.FAILURE
        if not self.ctx.move_to_joints(q_drop, attach=(self.bb.part, self.bb.T_rel)):
            if self.ctx.stopped():
                self.bb.pick_status = "aborted"
                self.feedback_message = "aborted"
                return Status.FAILURE
            print(f"Place failed from home for {self.bb.part}")
            self.feedback_message = "place move failed"
            return Status.FAILURE
        if self.ctx.stopped():
            self.bb.pick_status = "aborted"
            self.feedback_message = "aborted"
            return Status.FAILURE
        self.feedback_message = "at drop zone"
        return Status.SUCCESS


class ReleaseAtDropZone(PandaBehaviour):
    def __init__(self, ctx, name="ReleaseAtDropZone"):
        super().__init__(name, ctx, reads=("part", "part_cols"), writes=("pick_status",))

    def _execute(self):
        if self.ctx.is_real_robot():
            self.ctx.open_gripper()
        self.ctx.detach_part_spheres(self.bb.part_cols)
        self.ctx.sync_part_colliders(self.bb.part)
        self.ctx.set_part_collision_enabled(self.bb.part, False)
        self.bb.pick_status = "done"
        self.feedback_message = "placed"
        return Status.SUCCESS


class DropBackInBin(PandaBehaviour):
    def __init__(self, ctx, name="DropBackInBin"):
        super().__init__(
            name, ctx,
            reads=("op", "part", "part_cols", "g_pos", "tool_quat", "T_rel", "pick_status"),
            writes=("pick_status",),
        )

    def _execute(self):
        if self.bb.pick_status == "aborted" or self.ctx.stopped():
            self.bb.pick_status = "aborted"
            self.feedback_message = "aborted"
            return Status.FAILURE

        op = self.bb.op
        part = self.bb.part
        part_cols = self.bb.part_cols
        bin_frame = self.ctx.obstacle_frames.get(self.ctx.box_for(op["name"]))
        base = np.array(bin_frame.position if bin_frame is not None else self.bb.g_pos, dtype=float)
        above = base + np.array([0.0, 0.0, self.ctx.BIN_DROP_HEIGHT])
        print(
            f"[drop-back] carrying {part} to {np.round(above, 3)}, "
            f"{self.ctx.BIN_DROP_HEIGHT * 100:.0f} cm above "
            f"{'the bin' if bin_frame is not None else 'the pick position'}"
        )

        if not self.ctx.go_to(above, self.bb.tool_quat, attach=(part, self.bb.T_rel)):
            if self.ctx.stopped():
                self.bb.pick_status = "aborted"
                return Status.FAILURE
            print("[drop-back] could not reach the point above the bin")
            self.ctx.detach_part_spheres(part_cols)
            self.bb.pick_status = "place_failed"
            return Status.FAILURE
        if self.ctx.stopped():
            self.bb.pick_status = "aborted"
            return Status.FAILURE

        if self.ctx.is_real_robot():
            self.ctx.open_gripper()

        self.ctx.detach_part_spheres(part_cols)
        self.ctx.remove_part(part)
        print(f"[drop-back] {part} released and removed from the scene")
        self.bb.pick_status = "grasp_failed"
        self.feedback_message = "dropped back"
        return Status.SUCCESS


class HandlePickOutcome(PandaBehaviour):
    def __init__(self, ctx, name="HandlePickOutcome"):
        super().__init__(
            name, ctx,
            reads=("op", "oid", "part", "pick_status", "grasp_attempts", "n_placed"),
            writes=("last_pick_ok", "grasp_attempts", "n_placed"),
        )

    def _execute(self):
        status = self.bb.pick_status
        op = self.bb.op
        oid = self.bb.oid
        part = self.bb.part
        self.bb.last_pick_ok = status != "pick_failed"
        timer = getattr(self.ctx, "timer", None)

        if status == "aborted":
            print("Stopped - leaving the pick and place loop")
            if timer is not None:
                timer.finish_operation("aborted")
            self.feedback_message = "aborted"
            return Status.FAILURE

        if status == "grasp_failed":
            attempts = dict(self.bb.grasp_attempts)
            attempts[oid] = attempts.get(oid, 0) + 1
            self.bb.grasp_attempts = attempts
            self.ctx.vision_update(oid, {k: None for k in self.ctx.POSE_KEYS})
            max_retries = self.ctx.MAX_GRASP_RETRIES
            print(f"Grasp failed for {part} (attempt {attempts[oid]}/{max_retries})")
            if not self.ctx.move_to_home(op["name"]):
                print("Could not reach home - stopping")
                if timer is not None:
                    timer.finish_operation("grasp_failed/home_failed")
                self.feedback_message = "home failed after grasp_failed"
                return Status.FAILURE
            if attempts[oid] >= max_retries:
                print(f"Giving up on operation {oid} ({op['name']}) after {max_retries} failed grasps")
                self.ctx.processed_ids.add(oid)
            if timer is not None:
                timer.finish_operation(f"grasp_failed {attempts[oid]}/{max_retries}")
            self.feedback_message = f"grasp_failed ({attempts[oid]}/{max_retries})"
            return Status.SUCCESS

        self.ctx.processed_ids.add(oid)

        if status == "done":
            self.bb.n_placed = self.bb.n_placed + 1
            self.ctx.order_mark_done(op["name"])
            if timer is not None:
                timer.finish_operation("done")
            self.feedback_message = f"placed ({self.bb.n_placed})"
            return Status.SUCCESS

        if status == "place_failed":
            print(f"Stopping: the robot may still be holding {part}")
            if timer is not None:
                timer.finish_operation("place_failed")
            self.feedback_message = "place_failed"
            return Status.FAILURE

        print(f"Skipping {part}")
        self.ctx.vision_update(oid, {k: None for k in self.ctx.POSE_KEYS})
        if timer is not None:
            timer.finish_operation(status or "skipped")
        self.feedback_message = f"skipped ({status})"
        return Status.SUCCESS


class ReportPickOrderResult(PandaBehaviour):
    def __init__(self, ctx, name="ReportPickOrderResult"):
        super().__init__(name, ctx, reads=("n_placed",))

    def _execute(self):
        n = self.bb.n_placed
        complete = not self.ctx.order_active()
        print(f"Finished: {n} part(s) placed")
        print("Order complete" if complete else "Order NOT complete - see the Order panel")
        self.feedback_message = f"{n} placed ({'complete' if complete else 'incomplete'})"
        return Status.SUCCESS


class FinalUpdateAndGoHome(PandaBehaviour):
    def __init__(self, ctx, name="FinalUpdateAndGoHome"):
        super().__init__(name, ctx, reads=("last_part_name",))

    def _execute(self):
        if self.ctx.stopped():
            self.feedback_message = "skipped (stopped)"
            return Status.SUCCESS
        self.ctx.update_obstacles()
        if not self.ctx.move_to_home(self.bb.last_part_name):
            print("Could not reach home")
            self.feedback_message = "home failed"
        else:
            self.feedback_message = "at home"
        return Status.SUCCESS
