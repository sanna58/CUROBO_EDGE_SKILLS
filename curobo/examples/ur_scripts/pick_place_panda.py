# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Command to execute: 
/home/sanna58/curobo/.venv/bin/python /home/sanna58/curobo/curobo/examples/getting_started/pick_place_panda.py --visualize --robot=ur15_custom_gripper.yml

Options:
--robot ur15_custom_gripper.yml
--robot ur10_custom_gripper.yml
--robot ur10e_custom_gripper.yml

Plan collision-free trajectories and grasp motions with GPU-accelerated optimization.

Motion planning finds a smooth, collision-free path from a start joint
configuration to a goal end-effector pose. cuRobo formulates this as a
trajectory optimization problem: it parameterizes the path as a sequence of
knot points and jointly optimizes them for smoothness (velocity, acceleration,
jerk costs) and feasibility (collision avoidance, joint limits). Multiple
trajectory seeds are optimized in parallel on the GPU, and the best
collision-free result is returned.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
import math
import html

import torch
import numpy as np
import matplotlib.pyplot as plt
import threading
from PIL import Image
from scipy.spatial.transform import Rotation as R
import collections

import io
import matplotlib

import curobo.runtime as runtime
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner
from curobo._src.solver.solver_ik import IKSolver
from curobo._src.solver.solver_trajopt import TrajOptSolver
from curobo.types import ContentPath, GoalToolPose, JointState, Pose, ToolPoseCriteria
from curobo.viewer import ViserVisualizer
from curobo.scene import Scene, Cuboid, Mesh, Sphere, Cylinder
from curobo.sphere_fit import SphereFitType
import trimesh

import rtde_control
import rtde_receive
import robotiq_gripper
import time

from wara_tables import Tables
from Openplx_loader import get_obstacle_collision_data, get_visual_mesh_data, parse_openplx_file, compose_pose_wxyz
from vision_client import detect_bins, detect_latch_point, detect_grasp_and_cuboid, get_hose_cuboids, warm_up as vision_warm_up

ROBOT_IP = "192.168.10.12" # ---> IP of the robot thorugh ethernet
DB_IP = "192.168.1.141" # --> IP of the external database server (eduroom/new network)
rtde_state = {"control": None, "receive": None, "connected": False}

UR_JOINT_ORDER = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint","wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
# HOME_JOINTS_UR = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 0.0250] # ---> Home joint configuration for robot to look in the box
# HOME_JOINTS_UR = [-2.38, -1.80, -1.23, -1.67, -4.70, 3.36, 0.0250] # ---> Home joint configuration for robot to look in the box
HOME_JOINTS_UR = [-95.59, -106.16, -153.86, 52.25, -239.55, 161.09, 0.0250]

CUBOID_KEYS = ["x", "y", "z", "qw", "qx", "qy", "qz", "sx", "sy", "sz"]

VISION_SETTLE_S = 1.5


def deg_to_rad(values):
    """Convert a number or a list of numbers from degrees to radians."""
    if isinstance(values, (int, float)):
        return math.radians(values)
    return [math.radians(v) for v in values]

HOME_JOINTS_UR = deg_to_rad(HOME_JOINTS_UR)

# ---> If pulling the box from below
EDGE_BOX_NAME = "Husqvarna"
EDGE_LOCAL_OFFSET = [0.0, 0.30, 0.05]          # edge point in the box frame (m)
EDGE_Z_OFFSET = -0.05                          # hover height above the edge point, along box +Z
SWEEP_DIR_LOCAL = np.array([0.0, 0.0, 1.0])   # sweep along box -X
SWEEP_LENGTH = 0.30
SWEEP_STEP = 0.10
TOOL_IN_BOX = R.from_euler("x", 90, degrees=True) * R.from_euler("z", 90, degrees=True)
UNHOOK_OFFSET = np.array([0.0, 0.0, -0.05]) # offset to unhook the box from the edge after sweeping (in box frame)
UNHOOK_FLANGE_ROT_DEG = 90.0                # fallback flange (wrist_3) rotation (deg) to unhook if linear unhook fails

SWEEP_DIR_WORLD = np.array([0.0, 1.0, 0.0])
HOVER_DIR_WORLD = np.array([0.0, 0.0, 1.0])
LATCH_ROLL_FIX = R.from_euler("z", 90, degrees=True)
HOVER_APPROACH_DIST = 0.05
UNHOOK_RETRACT_DIST = 0.20    # linear retract distance (m) along sweep_unit after unhooking
BIN_PULL_IK_SEEDS = 8         # lighter IK seed count for bin-pulling motions (except final above-bin view)
BIN_PULL_TRAJOPT_SEEDS = 2    # lighter trajopt seed count for bin-pulling motions (except final above-bin view)

ROTATE_ANGLE_DEG = 0.5 # angle to rotate the box around the X axis (in degrees)

SIMULATE_DETECTION = False   # TODO: set False once the real detection script exists
BIN_DROP_HEIGHT = 0.20
RACK_A_Z = -1.05              # Z height (m) for snapping rack_a to a detected bin's (x, y)
BIN_VIEW_Z_OFFSET = 0.60      # height (m) above bin center along bin normal to view inside the bin
BIN_VIEW_BACK_OFFSET = 0.30   # offset (m) along the bin's axis toward the robot base
BIN_VIEW_ROLL_DEG = 180.0     # optional roll (deg) around tool Z to align the wrist camera

HOSE_PART = "part_d"
HOSE_SERVICE = "hose_picking"
HOSE_LIFT_WAIT_S = 3.0
HOSE_WRIST3_TARGET_DEG = 165.0   # target wrist_3_joint angle (deg) after lifting a hose
# Fits inside box_b inner cavity (0.54 x 0.365 x 0.209 m) with ~6 cm wall margin & ~4 cm floor margin
HOSE_FALLBACK_DIMS = (0.42, 0.24, 0.14)
HOSE_DUMMY_Z_LOCAL = 0.115       # dummy cuboid center Z (m) in bin frame (bottom 4 cm above floor, top 18.5 cm)
HOSE_REJECT_DROP_DIST = 0.20     # vertical drop distance (m) before releasing a rejected hose

# Measured protective stop in force_control_check.py: [8.35, 10.52, 108.96] N (|F| ≈ 109.8 N)
PROTECTIVE_STOP_FORCE_N = 109.0
FORCE_THRESHOLD_N = 25.0       # ~23% of protective stop: stops after FORCE_CONSECUTIVE samples
FORCE_HARD_LIMIT_N = 55.0      # ~50% of protective stop: immediate single-sample stop on rigid impact
FORCE_BASELINE_SAMPLES = 20
FORCE_CONSECUTIVE = 2
FORCE_IGNORE_STEPS = 3
FORCE_POLL_DT = 0.008          # 125 Hz force polling during approach steps
JOINT_DEVIATION_RAD = 0.01     # |target_q - actual_q| that counts as "being blocked"; calibrate, see below
DEV_CONSECUTIVE = 2
APPROACH_SPEED_MPS = 0.10      # fixed linear TCP speed (m/s) during pre-grasp approach

def send_joint_trajectory_to_robot(rtde_c, trajectory, joint_names, dt,
                                    last_tstep=None, velocity=0.5,
                                    acceleration=0.5, lookahead_time=0.1, gain=300):
    """Stream a cuRobo interpolated trajectory to a UR robot via RTDE servoJ.

    IMPORTANT: joint_names must match the order used by your cuRobo robot
    config (planner.joint_names), which is remapped here to UR's fixed order.
    """
    traj = trajectory.squeeze(0)
    n_steps = traj.position.shape[-2]
    if last_tstep is not None:
        n_steps = int(last_tstep.view(-1)[0].item())

    idx_map = [joint_names.index(j) for j in UR_JOINT_ORDER]
    positions_np = traj.position.cpu().numpy()

    for i in range(n_steps):
        q = positions_np[0, i, :]
        q_ur = [float(q[j]) for j in idx_map]

        t_start = rtde_c.initPeriod()
        rtde_c.servoJ(q_ur, velocity, acceleration, dt, lookahead_time, gain)
        rtde_c.waitPeriod(t_start)

    rtde_c.servoStop()

class _SharedSceneMotionPlanner(MotionPlanner):
    """MotionPlanner that reuses an existing scene_collision_checker so obstacle updates stay in sync."""

    def __init__(self, config: MotionPlannerCfg, scene_collision_checker):
        self._shared_scene_collision_checker = scene_collision_checker
        super().__init__(config)

    def _initialize_components(self):
        self.scene_collision_checker = self._shared_scene_collision_checker
        self.ik_solver = IKSolver(self.config.ik_solver_config, self.scene_collision_checker)
        self.trajopt_solver = TrajOptSolver(
            self.config.trajopt_solver_config, self.scene_collision_checker
        )
        self.graph_planner = None
        if self.config.graph_planner_config is not None:
            self.graph_planner = PRMGraphPlanner(
                self.config.graph_planner_config, self.scene_collision_checker
            )


def interactive_motion_planning(robot_file="franka.yml", scene_file="collision_test.yml", port=8080):
    """Launch an interactive Viser viewer for motion planning."""
    
    t = Tables(db_host=DB_IP)
    movable_parts = {}
    attached_handles = {}   # slot index -> viser handle
    attached_idx = None
    processed_ids = set()
    pulled_boxes = set()
    order_home_override = {"pulled_ok": False, "joints": None}

    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=True,
        visualize_robot_spheres=True,
    )
    server = viser_viz._server
    
    gui_log = GuiLog(server)
    sys.stdout = _GuiStream(gui_log, sys.__stdout__)
    sys.stderr = _GuiStream(gui_log, sys.__stderr__)

    config = MotionPlannerCfg.create(robot=robot_file, scene_model=scene_file, collision_cache={"obb": 50, "mesh": 5}, num_ik_seeds=32, num_trajopt_seeds=6)
    planner = MotionPlanner(config)

    bin_pull_config = MotionPlannerCfg.create(
        robot=robot_file,
        scene_model=None,
        collision_cache=None,
        num_ik_seeds=BIN_PULL_IK_SEEDS,
        num_trajopt_seeds=BIN_PULL_TRAJOPT_SEEDS,
    )
    bin_pull_planner = _SharedSceneMotionPlanner(bin_pull_config, planner.scene_collision_checker)

    scene_cfg = config.scene_collision_cfg.scene_model
    obstacle_frames = viser_viz.add_scene(scene_cfg, add_control_frames=True)
    old_obstacle_poses = {
        k: Pose.from_numpy(obstacle_frames[k].position, obstacle_frames[k].wxyz)
        for k in obstacle_frames.keys()
    }
    initial_frame_poses = {
        k: (np.array(f.position, dtype=float), np.array(f.wxyz, dtype=float))
        for k, f in obstacle_frames.items()
    }

    current_state = planner.default_joint_state.clone().unsqueeze(0)

    print("Warming up motion planner...")
    planner.warmup(enable_graph=True, num_warmup_iterations=5)
    bin_pull_planner.warmup(enable_graph=True, num_warmup_iterations=3)
    interp_dt = planner.trajopt_solver.config.interpolation_dt
    is_moving = False

    estop_event = threading.Event()      # latched until "Release E-Stop"
    workers = []                          # worker threads, so release can wait for them

    planner_lock = threading.Lock()
    
    part_names = [a["name"] for a in t.select("Assets_library", where={"role": "part"}, order_by="name")]
    order_remaining = {}      # part name -> how many are still to be picked
    order_ordered = {}        # part name -> how many were ordered
    
    POSE_KEYS = ["x", "y", "z", "qw", "qx", "qy", "qz"]
    DETECT_RETRIES = 2
    
    vision_warming = {"busy": False}

    contact = {"hit": False}

    def read_force_baseline():
        """Average TCP force (Fx, Fy, Fz) while the robot is standing still."""
        rcv = rtde_state["receive"]
        samples = []
        for _ in range(FORCE_BASELINE_SAMPLES):
            samples.append(np.array(rcv.getActualTCPForce()[:3], dtype=float))
            time.sleep(0.01)
        return np.mean(samples, axis=0)
    
    order_lock = threading.Lock()

    def stopped():
        return estop_event.is_set() or not is_moving

    def start_worker(fn, *args):
        workers[:] = [w for w in workers if w.is_alive()]
        th = threading.Thread(target=fn, args=args, daemon=True)
        workers.append(th)
        th.start()

    def box_for(part_name):
        return f"{part_name}_box"
    
    def vision_clear():
        ids = [r["object_id"] for r in t.select("vision", columns=["object_id"])]
        if ids:
            t.delete("vision", where={"object_id": ids})        # list -> IN / ANY

    def vision_insert(row: dict):
        t.insert("vision", row, returning=None)

    def vision_update(object_id, values: dict):
        t.update("vision", values, where={"object_id": object_id})
        
    def has_pose(v):
        try:
            return all(v[k] is not None and v[k] != "" and float(v[k]) == float(v[k]) for k in POSE_KEYS)
        except (TypeError, ValueError, KeyError):
            return False

    def get_vision_row(object_id):
        rows = t.select("vision", where={"object_id": object_id})
        return rows[0] if rows else None
    
    def run_detection(op_row, success=True, hose=False):
        """One vision call -> (grasp_pose, cuboid, bin_pose), all in the base frame."""
        if SIMULATE_DETECTION:
            print(f"[detect] SIMULATED detection for {op_row['name']}")
            return ([{"x": 0.6, "y": 0.0, "z": 0.3, "qw": 0.0, "qx": 1.0, "qy": 0.0, "qz": 0.0}],
                    {"x": 0.6, "y": 0.0, "z": 0.3, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                    "sx": 0.05, "sy": 0.05, "sz": 0.05},
                    None)
        js = get_robot_joint_state(planner) if rtde_state["connected"] else current_state
        T_base_tcp = _tool_T(js.squeeze(0))
        grasps, cuboid, bin_pose = detect_grasp_and_cuboid(T_base_tcp, success=success, part=op_row["name"], service=HOSE_SERVICE if hose else "bin-picking")
        if hose and grasps and cuboid is None:
            # hoses come without an OBB: spawn a bin-sized dummy cuboid centered inside the bin
            # (with clearance from walls and floor) so cuRobo must lift vertically to clear the bin walls.
            bp = bq = None
            if bin_pose is not None:
                bp = [float(bin_pose[k]) for k in ("x", "y", "z")]
                bq = [float(bin_pose[k]) for k in ("qw", "qx", "qy", "qz")]
            else:
                bf = obstacle_frames.get(box_for(op_row["name"]))
                if bf is not None:
                    bp = [float(v) for v in bf.position]
                    bq = [float(v) for v in bf.wxyz]
            if bp is not None:
                wp, wq = compose_pose_wxyz(bp, bq, [0.0, 0.0, HOSE_DUMMY_Z_LOCAL], [1.0, 0.0, 0.0, 0.0])
                cuboid = {
                    "x": float(wp[0]), "y": float(wp[1]), "z": float(wp[2]),
                    "qw": float(wq[0]), "qx": float(wq[1]), "qy": float(wq[2]), "qz": float(wq[3]),
                    "sx": HOSE_FALLBACK_DIMS[0], "sy": HOSE_FALLBACK_DIMS[1], "sz": HOSE_FALLBACK_DIMS[2],
                }
                print(f"[detect] no cuboid for the hose - using bin-fitted dummy cuboid {HOSE_FALLBACK_DIMS}")
            else:
                g = grasps[0]
                cuboid = {**{k: g[k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")},
                          "sx": HOSE_FALLBACK_DIMS[0], "sy": HOSE_FALLBACK_DIMS[1], "sz": HOSE_FALLBACK_DIMS[2]}
                print(f"[detect] no cuboid/bin for the hose - using fallback cuboid {HOSE_FALLBACK_DIMS} at grasp")
        if grasps:
            print(f"[detect] best grasp in base frame: {[round(grasps[0][k], 3) for k in ('x', 'y', 'z')]}")
        return grasps, cuboid, bin_pose
    
    def update_obstacles():
        for k in list(obstacle_frames.keys()):
            frame = obstacle_frames.get(k)
            if frame is None:
                continue  # frame was removed concurrently, skip this cycle

            new_pose = Pose.from_numpy(frame.position, frame.wxyz)

            if k not in old_obstacle_poses:
                # first time we've seen this frame (e.g. just added by vision sync) —
                # register its current pose as the baseline, don't treat it as a "drag"
                old_obstacle_poses[k] = new_pose.clone()
                continue

            if new_pose == old_obstacle_poses[k]:
                continue
            old_obstacle_poses[k] = new_pose.clone()

            # print("movable parts:", movable_parts)
            # print("obstacle frames:", obstacle_frames)

            if k in movable_parts:
                # Composite: one dragged frame drives several dependent poses
                # (collision box(es) + visual mesh), each a fixed local
                # offset from this frame -- recompute all of them now.
                body_pos = frame.position
                body_quat = frame.wxyz
                record = movable_parts[k]

                for col_info in record["collision"]:
                    world_pos, world_quat = compose_pose_wxyz(
                        body_pos, body_quat, col_info["local_pos"], col_info["local_quat"]
                    )
                    #print("position and orinetation of the wara assets", world_pos, world_quat)
                    
                    if col_info["kind"] == "visual_obj":
                        debug_handle = col_info.get("debug_handle")
                        if debug_handle is not None:
                            print("debug handle:", debug_handle)
                            debug_handle.local_pos = np.array(world_pos)
                            debug_handle.local_quat = np.array(world_quat)
                    else:
                        planner.scene_collision_checker.update_obstacle_pose(col_info["name"], Pose.from_list(world_pos + world_quat))

                if record["mesh"] is not None:
                    mesh_info = record["mesh"]
                    world_pos, world_quat = compose_pose_wxyz(
                        body_pos, body_quat, mesh_info["local_pos"], mesh_info["local_quat"]
                    )
                    mesh_info["handle"].position = np.array(world_pos)
                    mesh_info["handle"].wxyz = np.array(world_quat)
            else:
                # Simple: the frame's pose IS the obstacle's pose directly —
                # box2, drop_zone, vision-detected boxes, static OpenPLX parts.
                planner.scene_collision_checker.update_obstacle_pose(k, new_pose)
                #print("position and orientation of old assets", new_pose)

    def execute_trajectory(trajectory, last_tstep=None, force_guard=None, speed_mps=None):
        nonlocal current_state, is_moving
        traj = trajectory.squeeze(0)
        n_steps = traj.position.shape[-2]
        if last_tstep is not None:
            n_steps = int(last_tstep.view(-1)[0].item())

        if speed_mps is not None and speed_mps > 0 and n_steps >= 2:
            q_all = traj.position[0, :n_steps, :].cpu().numpy()
            pts = np.array([
                _tool_T(JointState.from_position(
                    traj.position[0, k, :].unsqueeze(0), joint_names=traj.joint_names
                ).squeeze(0))[:3, 3]
                for k in range(n_steps)
            ])
            seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
            total_len = float(cum_s[-1])
            if total_len > 1e-5:
                n_out = max(2, int(math.ceil(total_len / (speed_mps * interp_dt))) + 1)
                s_query = np.linspace(0.0, total_len, n_out)
                q_resampled = np.column_stack(
                    [np.interp(s_query, cum_s, q_all[:, d]) for d in range(q_all.shape[1])]
                )
                q_tensor = torch.tensor(
                    q_resampled, device=traj.position.device, dtype=traj.position.dtype
                ).unsqueeze(0)
                traj = JointState.from_position(q_tensor, joint_names=traj.joint_names)
                n_steps = n_out

        use_robot = rtde_state["connected"] and rtde_state["control"] is not None
        idx_map = [planner.joint_names.index(j) for j in UR_JOINT_ORDER] if use_robot else None
        hits = dev_hits = 0
        max_f = max_dev = 0.0
        step_dt = interp_dt

        for i in range(n_steps):
            if not is_moving or estop_event.is_set():
                if use_robot:
                    rtde_state["control"].servoStop()
                if i > 0:   # sim: remember where the robot actually stopped
                    current_state = JointState.from_position(
                        traj.position[0, i - 1, :].unsqueeze(0), joint_names=traj.joint_names)
                return
            waypoint = JointState.from_position(
                traj.position[0, i, :].unsqueeze(0),
                joint_names=traj.joint_names,
            )
            viser_viz.set_joint_state(waypoint.squeeze(0))
            update_attached_spheres(waypoint.squeeze(0))

            if use_robot:
                ctl, rcv = rtde_state["control"], rtde_state["receive"]
                q = traj.position[0, i, :].cpu().numpy()
                q_ur = [float(q[j]) for j in idx_map]
                t0 = time.time()
                if force_guard is None:
                    t_start = ctl.initPeriod()
                    ctl.servoJ(q_ur, 0.5, 0.5, interp_dt, 0.1, 150)
                    ctl.waitPeriod(t_start)
                else:
                    ctl.servoJ(q_ur, 0.5, 0.5, step_dt, 0.1, 150)
                    deadline = t0 + step_dt
                    while True:
                        if i >= FORCE_IGNORE_STEPS:
                            f = np.array(rcv.getActualTCPForce()[:3]) - force_guard["baseline"]
                            f_norm = float(np.linalg.norm(f))
                            f_axis = abs(float(f @ force_guard["dir"]))
                            dev = float(np.max(np.abs(np.array(rcv.getTargetQ()) - np.array(rcv.getActualQ()))))
                            max_f, max_dev = max(max_f, f_norm), max(max_dev, dev)
                            hits = hits + 1 if f_norm > FORCE_THRESHOLD_N else 0
                            dev_hits = dev_hits + 1 if dev > JOINT_DEVIATION_RAD else 0
                            if f_norm > FORCE_HARD_LIMIT_N or hits >= FORCE_CONSECUTIVE or dev_hits >= DEV_CONSECUTIVE:
                                ctl.servoStop(10.0)
                                contact["hit"] = True
                                print(f"[force] contact: |F|={f_norm:.1f} N (axis {f_axis:.1f} N), joint dev {dev:.4f} rad - approach stopped")
                                current_state = get_robot_joint_state(planner)
                                viser_viz.set_joint_state(current_state.squeeze(0))
                                return
                        remaining = deadline - time.time()
                        if remaining <= 0:
                            break
                        time.sleep(min(FORCE_POLL_DT, remaining))
            else:
                time.sleep(interp_dt)
        if force_guard is not None and use_robot:
            print(f"[force] approach finished without contact: max force {max_f:.1f} N, max joint dev {max_dev:.4f} rad")
        if use_robot:
            rtde_state["control"].servoStop()

        current_state = JointState.from_position(
            traj.position[0, n_steps - 1, :].unsqueeze(0),
            joint_names=traj.joint_names,
        )
#region Bin Pulling
    def pull_bin(box_name, pn):
        """Detect and pull one bin. Runs in the calling thread. Returns True on success."""
        nonlocal attached_idx

        def attach_box(EDGE_BOX_NAME=box_name):
            """Attach the box to the gripper link. Returns T_rel (tool -> box)."""
            nonlocal attached_idx
            frame = obstacle_frames[EDGE_BOX_NAME]
            box_cols = get_part_collision_names(EDGE_BOX_NAME)

            T_tool = _tool_T(current_state.squeeze(0))
            T_rel = np.linalg.inv(T_tool) @ _T(np.array(frame.position), np.array(frame.wxyz))

            T_end_in_link = np.eye(4)
            T_end_in_link[2, 3] = 0.142
            _, mask_before = _active_mask(current_state)
            s, mask_after = _active_mask(current_state)
            attached_idx = np.where(mask_after & ~mask_before)[0]

            clear_attached_spheres()
            return T_rel

        ok = False
        latched = False
        box_cols = get_part_collision_names(box_name)
        try:
            if not move_to_home(active_planner=bin_pull_planner):
                print("Could not reach home - stopping")
                return False
            js = get_robot_joint_state(planner) if rtde_state["connected"] else current_state
            bin_pose = detect_bins(_tool_T(js.squeeze(0)), bin_name=pn)       # <- bin_name
            if bin_pose is None:
                print(f"{box_name} not detected")
                return False
            if add_or_move_part(box_name, bin_pose, instance_name=box_name) is None:
                return False
            box_cols = get_part_collision_names(box_name)
            snap_rack_to_bin(bin_pose)
            update_obstacles()

            frame = obstacle_frames.get(box_name)
            if frame is None:
                print(f"'{box_name}' was not created")
                return
            
            w, x, y, z = frame.wxyz
            R_box = R.from_quat([x, y, z, w]) 

            js = get_robot_joint_state(planner) if rtde_state["connected"] else current_state
            try:
                latch = detect_latch_point(_tool_T(js.squeeze(0)), bin_name=pn)
            except Exception as e:
                print(f"[latch] failed: {e}")
                latch = None
            if latch is None or "qw" not in latch:
                print("No latching point - pull cancelled")
                return
            edge = np.array([latch["x"], latch["y"], latch["z"]], dtype=float)
            R_tool = R.from_quat([latch["qx"], latch["qy"], latch["qz"], latch["qw"]]) * LATCH_ROLL_FIX
            qx, qy, qz, qw = R_tool.as_quat()
            tool_quat = [qw, qx, qy, qz]   
            R_box = R_tool * TOOL_IN_BOX.inv()     

            hover = edge + HOVER_DIR_WORLD * EDGE_Z_OFFSET
            # Pull horizontally (parallel to the ground plane, world Z = 0) along TCP's Z projection toward robot base
            tcp_z_horiz = R_tool.apply([0.0, 0.0, 1.0])
            tcp_z_horiz[2] = 0.0
            tcp_z_horiz /= np.linalg.norm(tcp_z_horiz)
            to_base_horiz = np.array([-edge[0], -edge[1], 0.0], dtype=float)
            sweep_unit = tcp_z_horiz if np.dot(tcp_z_horiz, to_base_horiz) >= 0.0 else -tcp_z_horiz
            sweep_vec = sweep_unit * SWEEP_LENGTH
            
            # set_part_collision_enabled(box_name, False) # turning off so hand dont collide with box
            
            # Approach `hover` along the reverse sweep direction, so the last HOVER_APPROACH_DIST
            # of the motion is a straight line travelling opposite to the sweep.
            pre_hover = hover + sweep_unit * HOVER_APPROACH_DIST
            if not go_to(pre_hover, tool_quat, active_planner=bin_pull_planner):          # free-space move to the start of the run-in
                return
            if not go_linear(hover, R_tool, tool_quat, active_planner=bin_pull_planner):  # straight line, direction = -sweep
                return
            if not go_to(edge, tool_quat, active_planner=bin_pull_planner): # Move up so the box is hooked from the bottom
                return
            latched = True
            
            T_rel = attach_box(box_name)
            if not go_linear(edge + sweep_vec, R_tool, tool_quat, attach=(box_name, T_rel), active_planner=bin_pull_planner):
                return
                
            # planner.attachment_manager.detach(link_name="robotiq_hande_link", enable_obstacle_names=box_cols)
            clear_attached_spheres()
            attached_idx = None
            _sync_part_colliders(box_name)
            set_part_collision_enabled(box_name, False) # turning off so hand dont collide with box
                                
            if not go_linear(hover + sweep_vec + UNHOOK_OFFSET, R_tool, tool_quat, active_planner=bin_pull_planner):
                return
            latched = False
                
            rotate_part_about_axis(box_name, "y", ROTATE_ANGLE_DEG) # Rotate the box about the X axis
            
            unhook_pos = hover + sweep_vec + UNHOOK_OFFSET
            if not go_linear(unhook_pos + sweep_unit * UNHOOK_RETRACT_DIST, R_tool, tool_quat, active_planner=bin_pull_planner):
                return
            set_part_collision_enabled(box_name, True)

            # Move above the pulled bin center and look straight down perpendicular to the bin.
            bin_frame = obstacle_frames[box_name]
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
            view_pos = bin_center + bin_up * BIN_VIEW_Z_OFFSET + to_base * BIN_VIEW_BACK_OFFSET
            x_axis = np.cross(y_axis, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            R_view = R.from_matrix(np.column_stack([x_axis, y_axis, z_axis]))
            if BIN_VIEW_ROLL_DEG != 0.0:
                R_view = R_view * R.from_euler("z", BIN_VIEW_ROLL_DEG, degrees=True)
            qx, qy, qz, qw = R_view.as_quat()
            view_quat = [qw, qx, qy, qz]

            if not go_to(view_pos, view_quat):
                print(f"[pull_bin] could not reach bin viewing pose for {box_name}")
                return
            ok = True
        except Exception as e:
            print(f"[pull_bin] {box_name} failed: {e}")
        finally:
            if not ok and is_moving:
                if latched:
                    clear_attached_spheres()
                    attached_idx = None
                    rotate_flange_deg(UNHOOK_FLANGE_ROT_DEG)
                if not move_to_home():
                    print("Could not reach home")
                if latched:
                    set_part_collision_enabled(box_name, True)
        return ok and is_moving
#endregion

    def ensure_boxes_pulled(part_names_needed):
        nonlocal is_moving
        if is_moving:
            print("Robot is busy")
            return
        is_moving = True
        try:
            order_home_override["pulled_ok"] = False
            order_home_override["joints"] = None
            if not move_to_home(active_planner=bin_pull_planner):                 # stay at home when nothing needs pulling
                print("Could not reach home")
                return
            for pn in part_names_needed:
                box = box_for(pn)
                if box in pulled_boxes:
                    print(f"{box} already pulled")
                    continue
                print(f"=== Pulling {box} ===")
                if not pull_bin(box, pn):
                    print(f"Stopping: {box} was not pulled")
                    return
                pulled_boxes.add(box)
            order_home_override["pulled_ok"] = True
            print("All boxes for the order are pulled")
        finally:
            is_moving = False

    def on_edge_sweep(_):          # the "Pull Bin" button
        if estop_event.is_set():
            print("E-stop active - release it first")
            return
        parts = list(order_ordered.keys())
        if not parts:
            print("No active order")
            return
        missing = [p for p in parts if box_for(p) not in pulled_boxes]
        if not missing:
            print("All bins already pulled - nothing to do")
            return
        start_worker(ensure_boxes_pulled, missing)

#region Grasping
    def start_pick(hose=False):
        nonlocal is_moving
        if is_moving or estop_event.is_set():
            if estop_event.is_set():
                print("E-stop active - release it first")
            return

        if hose:
            if not order_ordered:
                print("No active order - place an order for part_d first")
                return
            if set(order_ordered.keys()) != {HOSE_PART}:
                print(f"Hose Picking only works with an order of {HOSE_PART}. Pick an order or pick hoses.")
                return

        def pick_and_place(op, grasps, cuboid, n_placed, wait_s=0.0):
            """Try each ranked grasp until the approach is plannable.
            Returns 'done', 'pick_failed', 'grasp_failed', 'place_failed' or 'aborted'."""
            nonlocal current_state, attached_idx
            APPROACH_DIST = 0.10
            RETRACT_DIST  = 0.40
            oid = op["object_id"]

            update_obstacles()
            if rtde_state["connected"]:
                current_state = get_robot_joint_state(planner)

            part = None
            for rank, grasp in enumerate(grasps, start=1):
                # write this candidate into the vision row and (re)create the part with it
                vision_update(oid, {k: float(grasp[k]) for k in POSE_KEYS})
                v = get_vision_row(oid)
                if v is None or not has_pose(v):
                    print(f"[grasp] candidate {rank}: pose not stored correctly - skipping")
                    continue
                part = add_vision_part(v, cuboid)
                if part is None:
                    continue

                part_cols = get_part_collision_names(part)
                set_part_collision_enabled(part, False)      # target must not block its own grasp

                frame = obstacle_frames[part]
                g_pos = np.array(frame.position, dtype=float)
                w, x, y, z = frame.wxyz
                R_tool = R.from_quat([x, y, z, w])
                tool_quat = [w, x, y, z]
                tool_z = R_tool.apply([0, 0, 1])
                pre_pos  = g_pos - tool_z * APPROACH_DIST
                lift_pos = g_pos - tool_z * RETRACT_DIST

                # 1) move to pre-grasp. Stored joint pre-grasp belongs to the part, not to a
                #    specific ranked grasp, so only use it for the best candidate.
                pre_js = grasp_joints_for(part) if rank == 1 else None
                ok = move_to_joints(pre_js) if pre_js is not None else go_to(pre_pos, tool_quat)

                # 2) linear approach along tool Z
                contact_hit = False
                if ok:
                    fg = None
                    if robot_toggle.value:
                        rtde_state["gripper"].move_and_wait_for_pos(0, 255, 255)   # open
                        time.sleep(0.3)                                             # let the arm settle
                        try:
                            rtde_state["control"].zeroFtSensor()
                            time.sleep(0.2)
                        except Exception as e:
                            print(f"[force] zeroFtSensor failed (using baseline only): {e}")
                        fg = {"baseline": read_force_baseline(), "dir": tool_z}
                    contact["hit"] = False
                    ok = go_linear(g_pos, R_tool, tool_quat, force_guard=fg, speed_mps=APPROACH_SPEED_MPS)
                    contact_hit = contact["hit"]

                if ok:
                    print(f"[grasp] candidate {rank}/{len(grasps)} is reachable")
                    break

                if stopped():                                 # e-stop / stop pressed, not a planning failure
                    remove_part(part)
                    return "aborted"

                print(f"[grasp] candidate {rank}/{len(grasps)} failed to plan"
                    + (" - trying next" if rank < len(grasps) else ""))
                remove_part(part)
                part = None

            if part is None:
                print(f"All {len(grasps)} grasp candidate(s) failed for operation {oid}")
                return "pick_failed"

            # 3) close the gripper (grasp verification happens right after lifting)
            if robot_toggle.value:
                rtde_state["gripper"].move_and_wait_for_pos(255, 255, 255)

            def attach_part_spheres(part_name, cols):
                nonlocal current_state, attached_idx
                if rtde_state["connected"]:
                    current_state = get_robot_joint_state(planner)
                js_now = planner.kinematics.get_active_js(current_state.clone())
                T_end_in_link = np.eye(4)
                T_end_in_link[2, 3] = 0.142
                T_link = _tool_T(current_state.squeeze(0)) @ np.linalg.inv(T_end_in_link)
                link_cuboids = _part_link_cuboids(part_name, T_link)
                _, mask_before = _active_mask(current_state)
                planner.attachment_manager.attach(
                    js_now, link_cuboids, num_spheres=30,
                    link_name="robotiq_hande_link",
                    sphere_fit_type=SphereFitType.VOXEL,
                    disable_obstacle_names=cols,
                )
                s, mask_after = _active_mask(current_state)
                attached_idx = np.where(mask_after & ~mask_before)[0]
                clear_attached_spheres()
                for i in attached_idx:
                    x, y, z, r = s[i]
                    attached_handles[i] = server.scene.add_icosphere(
                        f"/debug/attached/{i}", radius=float(r), color=(255, 0, 0),
                        position=(float(x), float(y), float(z)), opacity=0.4)

            def detach_part_spheres(cols):
                nonlocal attached_idx
                planner.attachment_manager.detach(link_name="robotiq_hande_link", enable_obstacle_names=cols)
                clear_attached_spheres()
                attached_idx = None

            # ---- attach: part becomes spheres on the gripper link ----
            frame = obstacle_frames[part]
            if contact_hit and not hose:
                # we stopped short of the planned grasp pose: re-anchor the part to where the tool really is
                # (for hoses the dummy cuboid is already centered safely inside the bin cavity)
                T_now = _tool_T(current_state.squeeze(0))
                q = R.from_matrix(T_now[:3, :3]).as_quat()
                frame = obstacle_frames[part]
                frame.position = tuple(T_now[:3, 3])
                frame.wxyz = (q[3], q[0], q[1], q[2])
                _sync_part_colliders(part)
            
            if rtde_state["connected"]:
                current_state = get_robot_joint_state(planner)
            T_rel = np.linalg.inv(_tool_T(current_state.squeeze(0))) @ _T(np.array(frame.position), np.array(frame.wxyz))
            if hose:
                # Attach the large bin-fitted dummy cuboid BEFORE planning to home so cuRobo
                # must extract the gripper + cuboid vertically out of the bin to avoid bin walls.
                attach_part_spheres(part, part_cols)
                lift_ok = move_to_joints(home_joints_for(op["name"]), attach=(part, T_rel))
                detach_part_spheres(part_cols)
                set_part_collision_enabled(part, False)
            else:
                lift_ok = move_to_joints(home_joints_for(op["name"]), attach=(part, T_rel))
            if not lift_ok:
                if stopped():
                    remove_part(part); return "aborted"
                remove_part(part); return "pick_failed"

            # 4) verify grasp right after returning to home
            if robot_toggle.value and not is_gripper_holding():
                rtde_state["gripper"].move_and_wait_for_pos(0, 255, 255)
                remove_part(part); return "grasp_failed"

            if hose:
                if not set_wrist3_deg(HOSE_WRIST3_TARGET_DEG, attach=(part, T_rel)):
                    return "aborted"
                if rtde_state["connected"]:
                    current_state = get_robot_joint_state(planner)
                T_base_tcp = _tool_T(current_state.squeeze(0))
                hose_accepted = False
                hose_cuboids = []
                try:
                    hose_accepted, hose_cuboids, _ = get_hose_cuboids(T_base_tcp)
                except Exception as e:
                    print(f"[hose] get_hose_cuboids failed: {e}")

                if not hose_accepted:
                    drop_pos = T_base_tcp[:3, 3] - np.array([0.0, 0.0, HOSE_REJECT_DROP_DIST])
                    R_cur = R.from_matrix(T_base_tcp[:3, :3])
                    qx, qy, qz, qw = R_cur.as_quat()
                    cur_quat = [qw, qx, qy, qz]
                    print(f"[hose] grasp not accepted - moving vertically down {HOSE_REJECT_DROP_DIST:.2f} m to drop {part}")
                    if not go_linear(drop_pos, R_cur, cur_quat, attach=(part, T_rel)):
                        if stopped():
                            remove_part(part); return "aborted"
                        print("[hose] could not move down before dropping - releasing from current position")
                    else:
                        # Rotate end-effector 90 deg around tool Z in whichever direction is reachable
                        if rtde_state["connected"]:
                            current_state = get_robot_joint_state(planner)
                        T_drop = _tool_T(current_state.squeeze(0))
                        p_drop = T_drop[:3, 3]
                        R_drop = R.from_matrix(T_drop[:3, :3])
                        rotated = False
                        for deg in (90.0, -90.0):
                            R_rot = R_drop * R.from_euler("z", deg, degrees=True)
                            rqx, rqy, rqz, rqw = R_rot.as_quat()
                            if go_to(p_drop, [rqw, rqx, rqy, rqz], attach=(part, T_rel)):
                                print(f"[hose] rotated end-effector by {deg:+.0f} deg before dropping")
                                rotated = True
                                break
                            if stopped():
                                remove_part(part); return "aborted"
                        if not rotated:
                            print("[hose] could not rotate +/-90 deg at drop pose - releasing as is")
                    if robot_toggle.value:
                        rtde_state["gripper"].move_and_wait_for_pos(0, 255, 255)
                    remove_part(part)
                    return "grasp_failed"

                if hose_cuboids:
                    replace_part_with_cuboids(part, hose_cuboids, T_base_tcp)
                    part_cols = get_part_collision_names(part)
                    T_rel = np.eye(4)
                    print(f"[hose] spawned {len(hose_cuboids)} hose cuboid(s) attached to TCP")

            if not is_moving:
                return "place_failed"
            if stopped():
                return "aborted"

            # ---- 2) attach the part to the gripper link at the lifted/home pose ----
            attach_part_spheres(part, part_cols)

            # ---- 3) plan the place from the current (post-lift) state, with the part attached ----
            def give_up_place():
                nonlocal attached_idx
                planner.attachment_manager.detach(link_name="robotiq_hande_link", enable_obstacle_names=part_cols)
                clear_attached_spheres()
                attached_idx = None

            def drop_back_in_bin():
                """Carry the part to BIN_DROP_HEIGHT above its bin, release it, remove it from the scene.
                Returns 'grasp_failed' (treated like an empty grasp), 'aborted', or 'place_failed' if even this fails."""
                bin_frame = obstacle_frames.get(box_for(op["name"]))
                base = np.array(bin_frame.position if bin_frame is not None else g_pos, dtype=float)
                above = base + np.array([0.0, 0.0, BIN_DROP_HEIGHT])
                print(f"[drop-back] carrying {part} to {np.round(above, 3)}, "
                    f"{BIN_DROP_HEIGHT * 100:.0f} cm above {'the bin' if bin_frame is not None else 'the pick position'}")

                if not go_to(above, tool_quat, attach=(part, T_rel)):
                    if stopped():
                        return "aborted"
                    print("[drop-back] could not reach the point above the bin")
                    give_up_place()                       # last resort: old behaviour
                    return "place_failed"
                if stopped():
                    return "aborted"

                if robot_toggle.value:
                    rtde_state["gripper"].move_and_wait_for_pos(0, 255, 255)   # open: release the part

                nonlocal attached_idx
                planner.attachment_manager.detach(link_name="robotiq_hande_link", enable_obstacle_names=part_cols)
                clear_attached_spheres()
                attached_idx = None
                remove_part(part)
                print(f"[drop-back] {part} released and removed from the scene")
                return "grasp_failed"

            q_drop = drop_joints()
            if q_drop is None:
                print("No drop_zone joints stored - cannot place")
                give_up_place()
                return drop_back_in_bin()

            # ---- 3+4) carry the part from home to the drop joints ----
            if not move_to_joints(q_drop, attach=(part, T_rel)):
                if stopped():
                    return "aborted"
                print(f"Place failed from home for {part}")
                return drop_back_in_bin()
                
            if stopped():
                return "aborted"
            if robot_toggle.value:
                rtde_state["gripper"].move_and_wait_for_pos(0, 255, 255)

            planner.attachment_manager.detach(link_name="robotiq_hande_link", enable_obstacle_names=part_cols)
            clear_attached_spheres()
            attached_idx = None
            _sync_part_colliders(part)
            set_part_collision_enabled(part, False)
            return "done"
        
        def plan_grasp_and_execute():
            nonlocal is_moving, current_state
            if not order_active():
                print("No active order - place an order first")
                return
            
            is_moving = True
            try:
                if order_home_override["pulled_ok"] and order_home_override["joints"] is None:
                    if rtde_state["connected"]:
                        current_state = get_robot_joint_state(planner)
                    q_cur = current_state.position.squeeze(0).cpu().numpy()
                    order_home_override["joints"] = [
                        float(q_cur[planner.joint_names.index(j)]) for j in UR_JOINT_ORDER
                    ] + [0.0]
                    print(f"[home] using current post-pull pose as home for this order: "
                          f"{[round(math.degrees(v), 1) for v in order_home_override['joints'][:6]]} deg")
                n_placed = 0
                last_part_name = next(iter(order_ordered), None)
                grasp_attempts = {}          # object_id -> failed grasps so far
                MAX_GRASP_RETRIES = 2
                last_pick_ok = True     # result of the previous pick, sent to the vision service
                while is_moving and order_active():
                    op = next_pending_vision_row()          # next operation in the list
                    if op is None:
                        print("Operation list exhausted")
                        break
                    last_part_name = op["name"]

                    # 1) go where the camera can see the bin
                    if not move_to_home(op["name"]):
                        print("Could not reach home - stopping")
                        break

                    # 2) detect ONE object of this type (retry a couple of times)
                    grasps = []
                    cuboid = bin_pose = None
                    for attempt in range(1, DETECT_RETRIES + 1):
                        try:
                            grasps, cuboid, b = run_detection(op, success=last_pick_ok, hose=hose)
                            if b is not None:
                                bin_pose = b          # keep the bin even if the grasp is missing
                        except Exception as e:
                            print(f"[detect] failed: {e}")
                            grasps, cuboid = [], None
                        if grasps and cuboid is not None:
                            break
                        print(f"[detect] no {op['name']} found (attempt {attempt}/{DETECT_RETRIES})")

                    # 2b) snap the bin to the detected bin center (skipped if none was reported)
                    if bin_pose is not None:
                        bin_name = box_for(op["name"])
                        if add_or_move_part(bin_name, bin_pose, instance_name=bin_name) is not None:
                            update_obstacles()
                            print(f"[bin] {bin_name} snapped to {[round(bin_pose[k], 3) for k in ('x', 'y', 'z')]}")
                        else:
                            print(f"[bin] could not add {bin_name} - continuing without it")

                    if not grasps or cuboid is None:
                        print(f"Skipping operation {op['object_id']} ({op['name']}): not detected")
                        processed_ids.add(op["object_id"])
                        continue

                    # 3+4) pick and place, trying up to 3 ranked grasps
                    part = f"{op['name']}_{op['object_id']}"
                    print(f"=== Pick and place {part} ({len(grasps)} grasp candidate(s)) ===")
                    
                    status = pick_and_place(op, grasps, cuboid, n_placed, wait_s=HOSE_LIFT_WAIT_S if hose else 0.0)

                    last_pick_ok = (status != "pick_failed")

                    if status == "aborted":
                        print("Stopped - leaving the pick and place loop")
                        break

                    if status == "grasp_failed":
                        # pick_and_place already reopened the gripper and removed the part from the scene
                        oid = op["object_id"]
                        grasp_attempts[oid] = grasp_attempts.get(oid, 0) + 1
                        vision_update(oid, {k: None for k in POSE_KEYS})   # clear the stale pose
                        print(f"Grasp failed for {part} (attempt {grasp_attempts[oid]}/{MAX_GRASP_RETRIES})")
                        if not move_to_home(op["name"]):
                            print("Could not reach home - stopping")
                            break
                        if grasp_attempts[oid] >= MAX_GRASP_RETRIES:
                            print(f"Giving up on operation {oid} ({op['name']}) after {MAX_GRASP_RETRIES} failed grasps")
                            processed_ids.add(oid)
                        continue          # not processed -> the same operation is detected again

                    processed_ids.add(op["object_id"])

                    if status == "done":
                        n_placed += 1
                        order_mark_done(op["name"])
                    elif status == "place_failed":
                        print(f"Stopping: the robot may still be holding {part}")
                        break
                    else:
                        print(f"Skipping {part}")
                        vision_update(op["object_id"], {k: None for k in POSE_KEYS})

                print(f"Finished: {n_placed} part(s) placed")
                print("Order complete" if not order_active()
                      else "Order NOT complete - see the Order panel")
                if not stopped():
                    update_obstacles()
                    if not move_to_home(last_part_name):
                        print("Could not reach home")
            finally:
                is_moving = False
        start_worker(plan_grasp_and_execute)
#endregion

    def get_part_collision_names(part_name):
        record = movable_parts.get(part_name)
        if record is None:
            return []
        return [c["name"] for c in record["collision"]]

    def drop_joints():
        """Joints (radians, UR order + gripper) from home_positions, row 'drop_zone'. None if missing."""
        try:
            row = t.get("home_positions", {"name": "drop_zone"})
        except Exception as e:
            print(f"[drop] database lookup failed: {e}")
            return None
        if row is None:
            print("[drop] no 'drop_zone' row in home_positions")
            return None
        j = [float(row[f"J{i}"]) for i in range(1, 8)]
        return [math.radians(v) for v in j[:6]] + [j[6]]

    def grasp_joints_for(part_name):
        """Pre-grasp joints (radians, UR order + gripper) from home_positions, row '<part>_grasp'.
        Returns None if the row is missing, so the caller can fall back to a pose-based plan.
        No default fallback here: a home pose is not a valid pre-grasp."""
        name = f"{part_name}_grasp"
        try:
            row = t.get("home_positions", {"name": name})
        except Exception as e:
            print(f"[grasp] database lookup failed for '{name}': {e}")
            return None
        if row is None:
            print(f"[grasp] no stored joints '{name}' - planning to the pre-grasp pose instead")
            return None
        j = [float(row[f"J{i}"]) for i in range(1, 8)]
        return [math.radians(v) for v in j[:6]] + [j[6]]   # J1-J6 in degrees, J7 (gripper) as is

    def _log_plan_failure(label, result):
        """Print concise diagnostic details from a failed cuRobo solver result."""
        if result is None:
            print(f"[plan] {label}: result is None")
            return
        parts = []
        status = getattr(result, "status", None)
        if status:
            parts.append(f"status={status}")
        metrics = getattr(result, "metrics", None) or getattr(result, "interpolated_metrics", None)
        if metrics is not None:
            cac = getattr(metrics, "costs_and_constraints", None)
            if cac is not None:
                names = getattr(cac, "names", None) or []
                vals = getattr(cac, "values", None)
                if vals is not None:
                    for name, v in zip(names, vals):
                        try:
                            mx = float(v.max().item())
                            if mx > 1e-4:
                                parts.append(f"{name}={mx:.4f}")
                        except Exception:
                            pass
        detail = ", ".join(parts) if parts else "no constraint details"
        print(f"[plan] {label} failed ({detail})")

    def move_to_joints(q_ur, tol=0.02, attach=None):
        """Collision-free joint-space move to q_ur (UR order, radians, + gripper value).
        attach = (part_name, T_rel) makes the part follow the gripper. Returns True on success."""
        nonlocal current_state
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)

        target_js = _js_from_ur(q_ur)
        err = (current_state.position.reshape(-1)[:6] - target_js.position.reshape(-1)[:6]).abs().max().item()
        if err < tol:
            return True

        result = planner.plan_cspace(
            planner.kinematics.get_active_js(target_js.clone()),
            planner.kinematics.get_active_js(current_state.clone()),
            max_attempts=10,
        )
        if result is None or result.success is None or not result.success.any():
            _log_plan_failure("move_to_joints", result)
            return False

        if attach is None:
            execute_trajectory(result.interpolated_trajectory, result.interpolated_last_tstep)
        else:
            _execute_attached(result.interpolated_trajectory, result.interpolated_last_tstep, *attach)
        return is_moving

    def move_to_home_attached(name, attach):
        """Like move_to_home, but carries the attached part (attach = (part_name, T_rel)).
        Returns True on success."""
        nonlocal current_state
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)

        home_js = _js_from_ur(home_joints_for(name))
        err = (current_state.position.reshape(-1)[:6] - home_js.position.reshape(-1)[:6]).abs().max().item()
        if err < 0.02:
            return True

        result = planner.plan_cspace(
            planner.kinematics.get_active_js(home_js.clone()),
            planner.kinematics.get_active_js(current_state.clone()),
        )
        if result is None or result.success is None or not result.success.any():
            print("Planning to home (with part attached) failed")
            return False

        _execute_attached(result.interpolated_trajectory, result.interpolated_last_tstep, *attach)
        return is_moving

    def go_to(pos, quat_wxyz, attach=None, linear_axis=None, force_guard=None, speed_mps=None, active_planner=None):
        """Plan a move of the tool to `pos` and execute it.
        linear_axis ("x"/"y"/"z", in the goal's tool frame) makes the path a straight line."""
        """attach = (part_name, T_rel) or None"""
        nonlocal current_state
        mp = active_planner if active_planner is not None else planner
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(mp)
        goal = Pose.from_numpy(np.array(pos, dtype=float), np.array(quat_wxyz))
        frame = mp.tool_frames[0]

        if linear_axis is not None:
            mp.update_tool_pose_criteria({frame: ToolPoseCriteria.linear_motion(
                axis=linear_axis, non_terminal_scale=1.0, project_distance_to_goal=True)})
        try:
            res = mp.plan_pose(
                GoalToolPose.from_poses({frame: goal}, num_goalset=1),
                mp.kinematics.get_active_js(current_state.clone()),
                enable_graph_attempt=3,
            )
        finally:
            if linear_axis is not None:
                mp.update_tool_pose_criteria({frame: ToolPoseCriteria()})   # back to the default

        if res is None or res.success is None or not res.success.any():
            print(f"Planning failed for waypoint {np.round(pos, 3)}")
            return False
        if attach is None:
            execute_trajectory(res.interpolated_trajectory, res.interpolated_last_tstep,
                               force_guard=force_guard, speed_mps=speed_mps)
        else:
            _execute_attached(res.interpolated_trajectory, res.interpolated_last_tstep, *attach)
        return is_moving

    def go_linear(target, R_tool, tool_quat, attach=None, fallback_steps=3, force_guard=None, speed_mps=None, active_planner=None):
        """Straight-line move from the current tool position to `target`.
        Uses linear_motion if the direction is along a tool axis, otherwise small steps."""
        start = _tool_T(current_state.squeeze(0))[:3, 3]
        d = np.array(target, dtype=float) - start
        dist = np.linalg.norm(d)
        if dist < 1e-4:
            return True
        d_tool = R_tool.inv().apply(d / dist)
        idx = int(np.argmax(np.abs(d_tool)))
        # print("[linear] direction in tool frame:", np.round(d_tool, 2))
        if abs(d_tool[idx]) >= 0.95:
            return go_to(target, tool_quat, attach, linear_axis="xyz"[idx],
                         force_guard=force_guard, speed_mps=speed_mps,
                         active_planner=active_planner)
        print("[linear] not along a tool axis - using stepped move")
        for k in range(1, fallback_steps + 1):
            if not go_to(start + d * k / fallback_steps, tool_quat, attach,
                         force_guard=force_guard, speed_mps=speed_mps,
                         active_planner=active_planner):
                return False
            if contact["hit"]:
                return True
        return True
    
    def set_part_collision_enabled(part_name, enabled):
                names = get_part_collision_names(part_name)
                if not names:
                    print(f"[warn] no collision shapes found for '{part_name}'")
                    return
                for n in names:
                    planner.scene_collision_checker.enable_obstacle(n, enable=enabled)

    def _js_from_ur(q_ur):
        """Build a cuRobo JointState (planner joint order) from joints in UR order."""
        q_by_name = dict(zip(UR_JOINT_ORDER, q_ur))
        q_by_name.update({"robotiq_hande_left_finger_joint": 0.0125,
                        "robotiq_hande_right_finger_joint": 0.0125})
        reordered = [q_by_name[n] for n in planner.joint_names]
        q_tensor = torch.tensor([reordered], device="cuda", dtype=torch.float32)
        return JointState.from_position(q_tensor, joint_names=planner.joint_names)

    def rotate_flange_deg(angle_deg=90.0, duration_s=1.0):
        """Rotate ONLY the robot flange (wrist_3_joint) by angle_deg in place."""
        nonlocal current_state
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)

        q0 = current_state.position.squeeze(0).cpu().numpy().copy()
        w3_idx = planner.joint_names.index("wrist_3_joint")
        delta = math.radians(angle_deg)
        if abs(q0[w3_idx] + delta) > 2.0 * math.pi - 0.05:
            delta = -delta
        q1 = q0.copy()
        q1[w3_idx] = q0[w3_idx] + delta

        n_steps = max(2, int(round(duration_s / interp_dt)))
        use_robot = rtde_state["connected"] and rtde_state["control"] is not None
        idx_map = [planner.joint_names.index(j) for j in UR_JOINT_ORDER] if use_robot else None

        print(f"[unhook] rotating flange (wrist_3_joint) by {math.degrees(delta):.1f} deg to unhook")
        for i in range(1, n_steps + 1):
            if not is_moving or estop_event.is_set():
                if use_robot:
                    rtde_state["control"].servoStop()
                return False
            qi = q0 + (i / n_steps) * (q1 - q0)
            wp = JointState.from_position(
                torch.tensor([qi], device="cuda", dtype=torch.float32),
                joint_names=planner.joint_names,
            )
            viser_viz.set_joint_state(wp.squeeze(0))
            if use_robot:
                ctl = rtde_state["control"]
                t_start = ctl.initPeriod()
                ctl.servoJ([float(qi[j]) for j in idx_map], 0.5, 0.5, interp_dt, 0.1, 150)
                ctl.waitPeriod(t_start)
            else:
                time.sleep(interp_dt)
            current_state = wp

        if use_robot:
            rtde_state["control"].servoStop()
        return True

    def set_wrist3_deg(target_deg, attach=None, max_vel_rad_s=1.5):
        """Turn ONLY wrist_3_joint smoothly to an absolute target angle (degrees)."""
        nonlocal current_state
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)

        q0 = current_state.position.squeeze(0).cpu().numpy().copy()
        w3_idx = planner.joint_names.index("wrist_3_joint")
        target_rad = math.radians(target_deg)
        delta = target_rad - float(q0[w3_idx])
        if abs(delta) < 1e-3:
            return True

        q1 = q0.copy()
        q1[w3_idx] = target_rad
        duration_s = max(0.3, abs(delta) / max_vel_rad_s)
        n_steps = max(2, int(round(duration_s / interp_dt)))
        use_robot = rtde_state["connected"] and rtde_state["control"] is not None
        idx_map = [planner.joint_names.index(j) for j in UR_JOINT_ORDER] if use_robot else None

        print(f"[hose] turning wrist_3_joint from {math.degrees(q0[w3_idx]):.1f} deg to {target_deg:.1f} deg")
        for i in range(1, n_steps + 1):
            if not is_moving or estop_event.is_set():
                if use_robot:
                    rtde_state["control"].servoStop()
                return False
            qi = q0 + (i / n_steps) * (q1 - q0)
            wp = JointState.from_position(
                torch.tensor([qi], device="cuda", dtype=torch.float32),
                joint_names=planner.joint_names,
            )
            viser_viz.set_joint_state(wp.squeeze(0))
            if use_robot:
                ctl = rtde_state["control"]
                t_start = ctl.initPeriod()
                ctl.servoJ([float(qi[j]) for j in idx_map], 0.5, 0.5, interp_dt, 0.1, 150)
                ctl.waitPeriod(t_start)
            else:
                time.sleep(interp_dt)
            if attach is not None:
                attach_name, T_rel_part = attach
                T_new = _tool_T(wp.squeeze(0)) @ T_rel_part
                q = R.from_matrix(T_new[:3, :3]).as_quat()
                f = obstacle_frames[attach_name]
                f.position = tuple(T_new[:3, 3])
                f.wxyz = (q[3], q[0], q[1], q[2])
            current_state = wp

        if use_robot:
            rtde_state["control"].servoStop()
        return True

    def move_to_home(name=None, active_planner=None):
        """Plan and execute a collision-free move to a named home position. Returns True on success.
        name=None -> the one chosen by the current order."""
        nonlocal current_state
        mp = active_planner if active_planner is not None else planner
        if name is None:
            name = home_name_for_order()
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(mp)

        home_js = _js_from_ur(home_joints_for(name))

        # Skip the move if we're already there, the joint comparison is done according to their position in tensor, to generalize- add the check to be done by names
        err = (current_state.position.reshape(-1)[:6] - home_js.position.reshape(-1)[:6]).abs().max().item()
        if err < 0.02:
            return True

        goal_js = mp.kinematics.get_active_js(home_js.clone())
        result = mp.plan_cspace(
            goal_js,
            mp.kinematics.get_active_js(current_state.clone()),
            max_attempts=10,
        )
        if result is None or result.success is None or not result.success.any():
            _log_plan_failure(f"move_to_home({name})", result)
            # Fallback: lift straight up clear of the bin/rack and retry going home
            T_cur = _tool_T(current_state.squeeze(0))
            retreat_pos = T_cur[:3, 3] + np.array([0.0, 0.0, 0.25])
            qx, qy, qz, qw = R.from_matrix(T_cur[:3, :3]).as_quat()
            print("[home] trying upward retreat (+0.25 m) before retrying home...")
            if go_to(retreat_pos, [qw, qx, qy, qz], active_planner=mp):
                if rtde_state["connected"]:
                    current_state = get_robot_joint_state(mp)
                result = mp.plan_cspace(
                    goal_js,
                    mp.kinematics.get_active_js(current_state.clone()),
                    max_attempts=10,
                )
            if result is None or result.success is None or not result.success.any():
                _log_plan_failure(f"move_to_home({name}) after retreat", result)
                return False

        execute_trajectory(result.interpolated_trajectory, result.interpolated_last_tstep)
        time.sleep(VISION_SETTLE_S)
        return is_moving

    def home_joints_for(name):
        """Joints (radians, UR order + gripper) from the home_positions table, or HOME_JOINTS_UR if missing."""
        if order_home_override["joints"] is not None and not (isinstance(name, str) and name.endswith("_bin_pull")):
            return order_home_override["joints"]
        if name is None:
            return HOME_JOINTS_UR
        try:
            row = t.get("home_positions", {"name": name})
        except Exception as e:
            print(f"[home] database lookup failed for '{name}': {e}")
            row = None
        if row is None:
            print(f"[home] no home position '{name}' - using the default")
            return HOME_JOINTS_UR
        j = [float(row[f"J{i}"]) for i in range(1, 8)]
        return [math.radians(v) for v in j[:6]] + [j[6]]     # J1-J6 are stored in degrees, J7 (gripper) is not converted

    def home_name_for_order():
        """part_a_bin_pull while the needed bins are not pulled, otherwise the part's own home."""
        parts = list(order_ordered.keys())
        if not parts:
            return None
        first = parts[0]
        if any(box_for(p) not in pulled_boxes for p in parts):
            return f"{first}_bin_pull"
        return first

    def _execute_attached(trajectory, last_tstep, attach_name, T_rel):
        """Step through a trajectory while a visual obstacle stays rigidly
        offset from the end-effector — i.e. as if the robot were carrying it."""
        nonlocal current_state
        traj = trajectory.squeeze(0)
        n_valid = int(last_tstep.view(-1)[0].item())
        use_robot = rtde_state["connected"] and rtde_state["control"] is not None
        idx_map = [planner.joint_names.index(j) for j in UR_JOINT_ORDER] if use_robot else None
        positions_np = traj.position.cpu().numpy()

        for i in range(n_valid):
            if not is_moving or estop_event.is_set():
                if use_robot:
                    rtde_state["control"].servoStop()
                if i > 0:
                    current_state = JointState.from_position(
                        traj.position[0, i - 1, :].unsqueeze(0), joint_names=traj.joint_names)
                return
            wp = JointState.from_position(traj.position[0, i, :].unsqueeze(0), joint_names=traj.joint_names)
            viser_viz.set_joint_state(wp.squeeze(0))
            update_attached_spheres(wp.squeeze(0))      # red spheres now follow the robot
            if use_robot:
                q_ur = [float(positions_np[0, i, j]) for j in idx_map]
                t0 = rtde_state["control"].initPeriod()
                rtde_state["control"].servoJ(q_ur, 0.5, 0.5, interp_dt, 0.1, 150)
                rtde_state["control"].waitPeriod(t0)
            else:
                time.sleep(interp_dt)

            T_new = _tool_T(wp.squeeze(0)) @ T_rel
            q = R.from_matrix(T_new[:3, :3]).as_quat()  # xyzw
            f = obstacle_frames[attach_name]
            f.position = tuple(T_new[:3, 3])
            f.wxyz = (q[3], q[0], q[1], q[2])

        current_state = JointState.from_position(
            traj.position[0, n_valid - 1, :].unsqueeze(0), joint_names=traj.joint_names)

    def _tool_T(js):
        kin = planner.compute_kinematics(planner.kinematics.get_active_js(js))
        p = kin.tool_poses.to_dict()[planner.tool_frames[0]]
        return _T(p.position.squeeze().cpu().numpy(), p.quaternion.squeeze().cpu().numpy())

    def _T(pos, wxyz):
        T = np.eye(4)
        T[:3, :3] = R.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
        T[:3, 3] = pos
        return T

    def _sync_part_colliders(part_name):
        """Write the part's current frame pose back to its world colliders."""
        frame = obstacle_frames[part_name]
        for c in movable_parts[part_name]["collision"]:
            wp, wq = compose_pose_wxyz(frame.position, frame.wxyz, c["local_pos"], c["local_quat"])
            planner.scene_collision_checker.update_obstacle_pose(c["name"], Pose.from_list(list(wp) + list(wq)))
        old_obstacle_poses[part_name] = Pose.from_numpy(frame.position, frame.wxyz)

    def snap_rack_to_bin(bin_pose, rack_name="rack_a"):
        """Move rack_a to the detected bin's (x, y) and RACK_A_Z, copy the bin's Z rotation,
        and sync all colliders and visuals for collision avoidance."""
        if rack_name not in movable_parts or rack_name not in obstacle_frames:
            print(f"[rack] '{rack_name}' not in scene yet - skipping snap")
            return
        frame = obstacle_frames[rack_name]
        frame.position = (float(bin_pose["x"]), float(bin_pose["y"]), float(RACK_A_Z))
        R_bin = R.from_quat([bin_pose["qx"], bin_pose["qy"], bin_pose["qz"], bin_pose["qw"]])
        bin_yaw = R_bin.as_euler("xyz", degrees=False)[2]
        w, x, y, z = frame.wxyz
        rack_euler = R.from_quat([x, y, z, w]).as_euler("xyz", degrees=False)
        rack_euler[2] = bin_yaw
        qx, qy, qz, qw = R.from_euler("xyz", rack_euler, degrees=False).as_quat()
        frame.wxyz = (float(qw), float(qx), float(qy), float(qz))
        _sync_part_colliders(rack_name)
        record = movable_parts[rack_name]
        if record.get("mesh") is not None:
            m = record["mesh"]
            wp, wq = compose_pose_wxyz(frame.position, frame.wxyz, m["local_pos"], m["local_quat"])
            m["handle"].position = np.array(wp)
            m["handle"].wxyz = np.array(wq)
        for c in record["collision"]:
            planner.scene_collision_checker.enable_obstacle(c["name"], enable=True)
        print(f"[rack] {rack_name} snapped to ({bin_pose['x']:.3f}, {bin_pose['y']:.3f}, {RACK_A_Z:.3f}), yaw={math.degrees(bin_yaw):.1f} deg")

    def rotate_part_about_axis(part_name, axis, angle_deg):
        """Rotate a part about an axis. The frame pose drives the debug
        colliders, the planner colliders and the visual mesh."""
        frame = obstacle_frames[part_name]
        R_start = R.from_quat([frame.wxyz[1], frame.wxyz[2], frame.wxyz[3], frame.wxyz[0]])
        # for k in range(1, steps + 1):
            # local X axis: post-multiply. For the WORLD X axis use
            # R.from_euler("x", ...) * R_start instead.
        R_k = R_start * R.from_euler(axis, angle_deg, degrees=True)
        x, y, z, w = R_k.as_quat()
        frame.wxyz = (w, x, y, z)
        # _sync_part_visuals(part_name)
        record = movable_parts.get(part_name)
        if record is None or record.get("mesh") is None:
            return
        frame = obstacle_frames[part_name]
        m = record["mesh"]
        wp, wq = compose_pose_wxyz(frame.position, frame.wxyz, m["local_pos"], m["local_quat"])
        m["handle"].position = np.array(wp)
        m["handle"].wxyz = np.array(wq)
        _sync_part_colliders(part_name)
    
    def _active_mask(js):
        kin = planner.compute_kinematics(planner.kinematics.get_active_js(js.clone()))
        s = kin.robot_spheres.detach().cpu().numpy().reshape(-1, 4)
        return s, s[:, 3] > 0
    
    def update_attached_spheres(js):
        if attached_idx is None or not attached_handles:
            return
        s, _ = _active_mask(js)
        for i, h in attached_handles.items():
            h.position = tuple(float(v) for v in s[i, :3])

    def clear_attached_spheres():
        for h in attached_handles.values():
            h.remove()
        attached_handles.clear()
    
    def _part_link_cuboids(part_name, T_link):
        """Part colliders expressed in the attach link's frame."""
        frame = obstacle_frames[part_name]
        T_inv = np.linalg.inv(T_link)
        out = []
        for c in movable_parts[part_name]["collision"]:
            wp, wq = compose_pose_wxyz(frame.position, frame.wxyz, c["local_pos"], c["local_quat"])
            T_l = T_inv @ _T(np.array(wp), np.array(wq))
            q = R.from_matrix(T_l[:3, :3]).as_quat()          # xyzw
            pose = list(T_l[:3, 3]) + [q[3], q[0], q[1], q[2]]  # xyz + wxyz
            out.append(Cuboid(name=c["name"], pose=pose, dims=c["dims"]))
        return out

    def on_robot_toggle(_):
        nonlocal current_state
        if robot_toggle.value:
            try:
                rtde_state["control"] = rtde_control.RTDEControlInterface(ROBOT_IP, frequency=1.0 / interp_dt)
                rtde_state["receive"] = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
                rtde_state["gripper"] = robotiq_gripper.RobotiqGripper()
                rtde_state["gripper"].connect(ROBOT_IP,63352)
                rtde_state["connected"] = True
                print(f"Connected to UR robot at {ROBOT_IP}")

                rtde_state["gripper"].activate()
                current_state = get_robot_joint_state(planner)
                viser_viz.set_joint_state(current_state.squeeze(0))

                default_q = planner.default_joint_state.position.cpu().numpy()
                actual_q = current_state.position.squeeze(0).cpu().numpy()
                joint_diff = abs(default_q - actual_q).max()
                if joint_diff > 0.5:
                    print(f"⚠ Robot is far from expected default pose (max joint diff {joint_diff:.2f} rad). "
                        f"Double check before moving.")
            except Exception as e:
                print(f"Failed to connect: {e}")
                robot_toggle.value = False
                rtde_state["connected"] = False
        else:
            if rtde_state["control"] is not None:
                rtde_state["control"].stopScript()
            rtde_state["control"] = None
            rtde_state["receive"] = None
            rtde_state["gripper"] = None
            rtde_state["connected"] = False
            print("Disconnected from robot")

    def add_movable_openplx_part(path, body_pos, body_quat, instance_name=None, visualize_colliders=True):
        """Load a part as ONE draggable gizmo that moves all of its collision
        shapes (boxes and cylinders) together, rigidly, as fixed local offsets
        from the body. No visual .obj mesh -- only collision geometry, shown
        as translucent debug shapes (grouped under /<part_name>/...) so you
        can visually confirm the collider shapes look right."""

        def xyzw_to_wxyz(q):
            x, y, z, w = q
            return [w, x, y, z]

        ASSETS_BASE = Path(os.environ.get("CUROBO_ROOT", Path.home()/"curobo"))
        abs_path = ASSETS_BASE / path 
        for body in parse_openplx_file(abs_path):
            name = instance_name

            control_frame = viser_viz.add_control_frame(f"/{name}", Pose.from_list(body_pos + body_quat))
            obstacle_frames[name] = control_frame
            old_obstacle_poses[name] = Pose.from_numpy(control_frame.position, control_frame.wxyz)

            part_record = {"collision": [], "mesh": None}
            
            # --- boxes ---
            for i, box in enumerate(body.collision_boxes):
                obstacle_name = f"{name}_box_{i}"    # collision-checker key: plain
                viser_name = f"/{name}/box_{i}"      # viser scene-tree path: hierarchical
                local_pos = box.local_pos
                local_quat = xyzw_to_wxyz(box.local_rot)
                world_pos, world_quat = compose_pose_wxyz(body_pos, body_quat, local_pos, local_quat)

                # if not planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
                #     cuboid = Cuboid(name=obstacle_name, pose=world_pos + world_quat, dims=box.size)
                #     planner.scene_collision_checker.data.add_obstacle(cuboid)
                if planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
                    planner.scene_collision_checker.update_obstacle_pose(
                        obstacle_name, Pose.from_list(world_pos + world_quat))
                    planner.scene_collision_checker.enable_obstacle(obstacle_name, enable=True)
                else:
                    cuboid = Cuboid(name=obstacle_name, pose=world_pos + world_quat, dims=box.size)
                    planner.scene_collision_checker.data.add_obstacle(cuboid)

                col_info = {"name": obstacle_name, "kind": "box", "dims": list(box.size),
                            "local_pos": local_pos, "local_quat": local_quat, "world_pos": world_pos, "world_quat": world_quat}

                if visualize_colliders:
                    debug_mesh = trimesh.creation.box(extents=box.size)
                    col_info["debug_handle"] = server.scene.add_mesh_trimesh(
                        viser_name, debug_mesh,
                        position=np.array(local_pos), wxyz=np.array(local_quat),
                    )

                part_record["collision"].append(col_info)

            # --- cylinders ---
            for i, cyl in enumerate(body.collision_cylinders):
                obstacle_name = f"{name}_cyl_{i}"
                viser_name = f"/{name}/cylinder_{i}"
                local_pos = cyl.local_pos
                local_quat = xyzw_to_wxyz(cyl.local_rot)
                world_pos, world_quat = compose_pose_wxyz(body_pos, body_quat, local_pos, local_quat)
                box_dims = [2 * cyl.radius, cyl.height, 2 * cyl.radius]

                # if not planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
                #     cuboid = Cuboid(name=obstacle_name, pose=world_pos + world_quat, dims=box_dims)
                #     planner.scene_collision_checker.data.add_obstacle(cuboid)
                if planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
                    planner.scene_collision_checker.update_obstacle_pose(
                        obstacle_name, Pose.from_list(world_pos + world_quat))
                    planner.scene_collision_checker.enable_obstacle(obstacle_name, enable=True)
                else:
                    cuboid = Cuboid(name=obstacle_name, pose=world_pos + world_quat, dims=box_dims)
                    planner.scene_collision_checker.data.add_obstacle(cuboid)

                col_info = {"name": obstacle_name, "kind": "cylinder", "dims": list(box_dims),
                            "local_pos": local_pos, "local_quat": local_quat, "world_pos": world_pos, "world_quat": world_quat}

                if visualize_colliders:
                    debug_mesh = trimesh.creation.box(extents=box_dims)
                    col_info["debug_handle"] = server.scene.add_mesh_trimesh(
                        viser_name, debug_mesh,
                        position=np.array(local_pos), wxyz=np.array(local_quat),
                    )

                part_record["collision"].append(col_info)

            movable_parts[name] = part_record
            
    def add_static_parts():
        # STATIC_PARTS = ["rack_a", "box_a", "box_b", "drop_zone", "Liu_frame"]
        STATIC_PARTS = ["rack_a", "drop_zone"]
        for a in t.select("Assets_library", where={"name": STATIC_PARTS}, order_by="name"):
            if a["name"] in movable_parts:      # already loaded, don't duplicate
                continue
            pos  = [a["x"], a["y"], a["z"]]
            quat = [a["qw"], a["qx"], a["qy"], a["qz"]]
            add_movable_openplx_part(a["openplx_path"], pos, quat, instance_name=a["name"])

    def next_pending_vision_row():
        """Lowest object_id not yet processed, re-read from the table each time."""
        for v in t.select("vision", order_by="object_id"):
            if v["object_id"] not in processed_ids:
                return v
        return None

    def add_vision_part(v, cuboid):
        """Add one vision object as a single detected cuboid. Returns its instance name or None."""
        name = f"{v['name']}_{v['object_id']}"
        if name in movable_parts:
            return name
        if cuboid is None:
            print(f"[warn] no cuboid for vision object {v['object_id']} ('{v['name']}') - skipped")
            return None

        g_pos = [float(v[k]) for k in ("x", "y", "z")]
        g_quat = [float(v[k]) for k in ("qw", "qx", "qy", "qz")]
        c_pos = np.array([cuboid[k] for k in ("x", "y", "z")], dtype=float)
        c_quat = [cuboid[k] for k in ("qw", "qx", "qy", "qz")]
        dims = [float(cuboid[k]) for k in ("sx", "sy", "sz")]

        # cuboid pose relative to the grasp frame
        T_local = np.linalg.inv(_T(np.array(g_pos), np.array(g_quat))) @ _T(c_pos, np.array(c_quat))
        qx, qy, qz, qw = R.from_matrix(T_local[:3, :3]).as_quat()
        local_pos = list(T_local[:3, 3])
        local_quat = [qw, qx, qy, qz]

        control_frame = viser_viz.add_control_frame(f"/{name}", Pose.from_list(g_pos + g_quat))
        obstacle_frames[name] = control_frame
        old_obstacle_poses[name] = Pose.from_numpy(control_frame.position, control_frame.wxyz)

        obstacle_name = f"{name}_cuboid"
        world_pose = list(c_pos) + list(c_quat)
        if planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
            planner.scene_collision_checker.update_obstacle_pose(obstacle_name, Pose.from_list(world_pose))
            planner.scene_collision_checker.enable_obstacle(obstacle_name, enable=True)
        else:
            planner.scene_collision_checker.data.add_obstacle(
                Cuboid(name=obstacle_name, pose=world_pose, dims=dims))

        col_info = {"name": obstacle_name, "kind": "box", "dims": dims,
                    "local_pos": local_pos, "local_quat": local_quat,
                    "world_pos": list(c_pos), "world_quat": list(c_quat)}
        col_info["debug_handle"] = server.scene.add_mesh_trimesh(
            f"/{name}/cuboid", trimesh.creation.box(extents=dims),
            position=np.array(local_pos), wxyz=np.array(local_quat))

        movable_parts[name] = {"collision": [col_info], "mesh": None}
        return name

    def replace_part_with_cuboids(part_name, cuboids, T_base_tcp):
        """Replace `part_name` with one or more base-frame cuboids anchored to T_base_tcp."""
        remove_part(part_name)
        tcp_pos = [float(v) for v in T_base_tcp[:3, 3]]
        qx, qy, qz, qw = R.from_matrix(T_base_tcp[:3, :3]).as_quat()
        tcp_quat = [float(qw), float(qx), float(qy), float(qz)]

        control_frame = viser_viz.add_control_frame(f"/{part_name}", Pose.from_list(tcp_pos + tcp_quat))
        obstacle_frames[part_name] = control_frame
        old_obstacle_poses[part_name] = Pose.from_numpy(control_frame.position, control_frame.wxyz)

        T_tcp_inv = np.linalg.inv(T_base_tcp)
        col_list = []
        for i, c in enumerate(cuboids):
            c_pos = np.array([c["x"], c["y"], c["z"]], dtype=float)
            c_quat = [float(c["qw"]), float(c["qx"]), float(c["qy"]), float(c["qz"])]
            dims = [float(c["sx"]), float(c["sy"]), float(c["sz"])]

            T_local = T_tcp_inv @ _T(c_pos, np.array(c_quat))
            lqx, lqy, lqz, lqw = R.from_matrix(T_local[:3, :3]).as_quat()
            local_pos = [float(v) for v in T_local[:3, 3]]
            local_quat = [float(lqw), float(lqx), float(lqy), float(lqz)]

            obstacle_name = f"{part_name}_hose_{i}"
            world_pose = [float(v) for v in c_pos] + c_quat
            if planner.scene_collision_checker.check_obstacle_exists(obstacle_name):
                planner.scene_collision_checker.update_obstacle_pose(obstacle_name, Pose.from_list(world_pose))
                planner.scene_collision_checker.enable_obstacle(obstacle_name, enable=True)
            else:
                planner.scene_collision_checker.data.add_obstacle(
                    Cuboid(name=obstacle_name, pose=world_pose, dims=dims))

            col_info = {
                "name": obstacle_name, "kind": "box", "dims": dims,
                "local_pos": local_pos, "local_quat": local_quat,
                "world_pos": [float(v) for v in c_pos], "world_quat": c_quat,
            }
            col_info["debug_handle"] = server.scene.add_mesh_trimesh(
                f"/{part_name}/hose_{i}", trimesh.creation.box(extents=dims),
                position=np.array(local_pos), wxyz=np.array(local_quat))
            col_list.append(col_info)

        movable_parts[part_name] = {"collision": col_list, "mesh": None}

    def add_or_move_part(asset_name, pose, instance_name=None):
            """Create the part from Assets_library at `pose` (dict with x,y,z,qw,qx,qy,qz).
            If it already exists, move it to the new pose. Returns the instance name or None."""
            name = instance_name or asset_name
            pos = [pose["x"], pose["y"], pose["z"]]
            quat = [pose["qw"], pose["qx"], pose["qy"], pose["qz"]]

            if name in movable_parts:                       # e.g. a second pull without Refresh
                f = obstacle_frames[name]
                f.position = tuple(pos)
                f.wxyz = tuple(quat)
                _sync_part_colliders(name)
                for c in movable_parts[name]["collision"]:
                    planner.scene_collision_checker.enable_obstacle(c["name"], enable=True)
                return name

            asset = t.get("Assets_library", {"name": asset_name})
            if asset is None or not asset["openplx_path"]:
                print(f"[warn] no asset '{asset_name}' with an openplx_path in Assets_library")
                return None
            add_movable_openplx_part(asset["openplx_path"], pos, quat, instance_name=name)
            return name

    def on_scene_update_toggle(_):
        # t.db.execute("ALTER TABLE vision ALTER COLUMN x DROP NOT NULL, ALTER COLUMN x DROP DEFAULT,ALTER COLUMN y  DROP NOT NULL, ALTER COLUMN y  DROP DEFAULT,  ALTER COLUMN z  DROP NOT NULL, ALTER COLUMN z  DROP DEFAULT,  ALTER COLUMN qw DROP NOT NULL, ALTER COLUMN qw DROP DEFAULT,  ALTER COLUMN qx DROP NOT NULL, ALTER COLUMN qx DROP DEFAULT,  ALTER COLUMN qy DROP NOT NULL, ALTER COLUMN qy DROP DEFAULT,  ALTER COLUMN qz DROP NOT NULL, ALTER COLUMN qz DROP DEFAULT;")
        if not scene_update_btn.value:
            return
        add_static_parts()

    def is_gripper_holding():
        """Read live gripper status/position; return True if an object is still held."""
        g = rtde_state["gripper"]
        pos = g._get_var(g.POS)
        status = robotiq_gripper.RobotiqGripper.ObjectStatus(g._get_var(g.OBJ))
        holding = status == robotiq_gripper.RobotiqGripper.ObjectStatus.STOPPED_INNER_OBJECT
        print(f"[gripper] post-lift check: position={pos}, status={status.name} -> {'holding object' if holding else 'EMPTY'}")
        return holding

    def remove_part(part_name):
        """Remove a part from the scene: colliders, debug shapes, mesh, frame and bookkeeping."""
        record = movable_parts.pop(part_name, None)
        if record is not None:
            for c in record["collision"]:
                try:
                    planner.scene_collision_checker.enable_obstacle(c["name"], enable=False)
                except Exception as e:
                    print(f"[remove] could not disable {c['name']}: {e}")
                dh = c.get("debug_handle")
                if dh is not None:
                    try:
                        dh.remove()
                    except Exception:
                        pass
            mesh = record.get("mesh")
            if mesh is not None:
                try:
                    mesh["handle"].remove()
                except Exception:
                    pass
        frame = obstacle_frames.pop(part_name, None)
        if frame is not None:
            try:
                frame.remove()
            except Exception as e:
                print(f"[remove] could not remove frame '{part_name}': {e}")
        old_obstacle_poses.pop(part_name, None)
    
    def on_refresh(_):
        nonlocal current_state, is_moving, attached_idx

        # 1) stop any running motion and give the worker thread time to exit
        if is_moving:
            is_moving = False
            time.sleep(1.5)

        # 2) release anything attached to the gripper (e.g. after a failed sweep)
        all_cols = [c["name"] for rec in movable_parts.values() for c in rec["collision"]]
        if attached_idx is not None:
            try:
                planner.attachment_manager.detach(
                    link_name="robotiq_hande_link", enable_obstacle_names=all_cols)
            except Exception as e:
                print(f"[refresh] detach failed: {e}")
        clear_attached_spheres()
        attached_idx = None

        # 3) remove everything added by Load Scene / Vision
        for name in list(movable_parts.keys()):
            record = movable_parts.pop(name)
            for c in record["collision"]:
                try:
                    planner.scene_collision_checker.enable_obstacle(c["name"], enable=False)
                except Exception as e:
                    print(f"[refresh] could not disable {c['name']}: {e}")
                dh = c.get("debug_handle")
                if dh is not None:
                    try:
                        dh.remove()
                    except Exception:
                        pass
            mesh = record.get("mesh")
            if mesh is not None:
                try:
                    mesh["handle"].remove()
                except Exception:
                    pass
            frame = obstacle_frames.pop(name, None)
            if frame is not None:
                try:
                    frame.remove()
                except Exception as e:
                    print(f"[refresh] could not remove frame '{name}': {e}")
            old_obstacle_poses.pop(name, None)

        # 4) put the scene-file obstacles back where they started
        for k, (p, q) in initial_frame_poses.items():
            f = obstacle_frames.get(k)
            if f is None:
                continue
            f.position = tuple(p)
            f.wxyz = tuple(q)
            try:
                planner.scene_collision_checker.update_obstacle_pose(k, Pose.from_numpy(p, q))
                planner.scene_collision_checker.enable_obstacle(k, enable=True)
            except Exception as e:
                print(f"[refresh] could not restore '{k}': {e}")
            old_obstacle_poses[k] = Pose.from_numpy(p, q)

        # 5) forget which vision objects were handled
        processed_ids.clear()

        # 6) robot: the real arm is left where it is, the simulated one goes back to default
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)
        else:
            current_state = planner.default_joint_state.clone().unsqueeze(0)
        viser_viz.set_joint_state(current_state.squeeze(0))

        # 7) untick the checkboxes
        scene_update_btn.value = False
        clear_order()
        pulled_boxes.clear()
        print("Scene refreshed")
        
    def get_robot_joint_state(planner):
        """Read the real robot's current joints and build a cuRobo JointState from them."""
        gripper_locked_values = {"robotiq_hande_left_finger_joint": 0.0125,
                "robotiq_hande_right_finger_joint": 0.0125}
        
        actual_q = rtde_state["receive"].getActualQ()  # UR order
        q_by_name = dict(zip(UR_JOINT_ORDER, actual_q))
        q_by_name.update(gripper_locked_values)
        reordered = [q_by_name[name] for name in planner.joint_names]

        q_tensor = torch.tensor([reordered], device="cuda", dtype=torch.float32)
        return JointState.from_position(q_tensor, joint_names=planner.joint_names)

    def _render_order():
        with order_lock:
            if not order_ordered:
                order_status.content = "**No active order**"
                return
            lines = ["| Part | Ordered | Done | Remaining |", "|---|---|---|---|"]
            for pn, n in order_ordered.items():
                rem = order_remaining.get(pn, 0)
                lines.append(f"| {pn} | {n} | {n - rem} | {rem} |")
            total_rem = sum(order_remaining.values())
            lines.append("")
            lines.append("**Order complete**" if total_rem == 0 else f"**{total_rem} part(s) remaining**")
            order_status.content = "\n".join(lines)

    def order_active():
        with order_lock:
            return any(v > 0 for v in order_remaining.values())

    def order_mark_done(part_name):
        with order_lock:
            if order_remaining.get(part_name, 0) > 0:
                order_remaining[part_name] -= 1
        _render_order()

    def clear_order():
        with order_lock:
            order_remaining.clear()
            order_ordered.clear()
        order_home_override["pulled_ok"] = False
        order_home_override["joints"] = None
        for w in order_inputs.values():
            w.value = 0
        _render_order()

    def on_place_order(_):
        if estop_event.is_set():
            print("E-stop active - release it first")
            return
        if is_moving:
            print("Cannot change the order while the robot is moving")
            return
        new_order = {pn: int(w.value) for pn, w in order_inputs.items() if int(w.value) > 0}
        if not new_order:
            print("Order is empty - set a count for at least one part")
            return

        # operation list: one row per unit, in the order the parts were requested
        vision_clear()                      # NOTE: replaces any old rows in the vision table
        processed_ids.clear()
        object_id = 1
        for pn, n in new_order.items():
            for _ in range(n):
                row = {"object_id": object_id, "name": pn}
                row.update({k: None for k in POSE_KEYS})     # blank until detected
                vision_insert(row)
                object_id += 1

        with order_lock:
            order_ordered.clear(); order_remaining.clear()
            order_ordered.update(new_order); order_remaining.update(new_order)
        order_home_override["pulled_ok"] = False
        order_home_override["joints"] = None
        for w in order_inputs.values():
            w.value = 0
        print(f"Order placed: {object_id - 1} operation(s) written to the vision table")
        _render_order()
        # threading.Thread(target=ensure_boxes_pulled, args=(list(new_order),), daemon=True).start()

    def on_estop(_):
        nonlocal is_moving
        estop_event.set()                 # latch: nothing new can start, running loops bail out
        is_moving = False
        print("!!! EMERGENCY STOP !!!")

        ctl = rtde_state.get("control")
        if rtde_state["connected"] and ctl is not None:
            try:
                ctl.servoStop(5.0)        # stop the servoJ stream right away
                time.sleep(3 * interp_dt) # let the streaming loop see the flag...
                ctl.servoStop(5.0)        # ...and catch a servoJ that was already in flight
            except Exception as e:
                print(f"[estop] robot stop failed: {e}")

        grip = rtde_state.get("gripper")
        if grip is not None:
            try:
                grip._set_var("GTO", 0)   # halt a gripper move in progress
            except Exception as e:
                print(f"[estop] gripper stop failed: {e}")

    def on_estop_release(_):
        nonlocal current_state
        if any(w.is_alive() for w in workers):
            print("[estop] worker still winding down - try again in a moment")
            return
        estop_event.clear()
        if rtde_state["connected"]:
            current_state = get_robot_joint_state(planner)
            viser_viz.set_joint_state(current_state.squeeze(0))
        print("E-stop released")

    def on_grasp(_):
        start_pick(hose=False)

    def on_hose_pick(_):
        start_pick(hose=True)
    
    estop_btn = server.gui.add_button("EMERGENCY STOP", color="red")
    estop_btn.on_click(on_estop)
    estop_release_btn = server.gui.add_button("Release E-Stop", color="yellow")
    estop_release_btn.on_click(on_estop_release)

    with server.gui.add_folder("Order"):
        order_inputs = {
            pn: server.gui.add_number(pn, initial_value=0, min=0, max=20, step=1)
            for pn in part_names
        }
        place_order_btn = server.gui.add_button("Place order", color="green")
        clear_order_btn = server.gui.add_button("Clear order")
        order_status = server.gui.add_markdown("**No active order**")
    place_order_btn.on_click(on_place_order)
    clear_order_btn.on_click(lambda _: clear_order() if not is_moving else print("Stop the robot first"))
    
    robot_toggle = server.gui.add_checkbox("Connect to Real Robot", initial_value=False)
    robot_toggle.on_update(on_robot_toggle)
    scene_update_btn = server.gui.add_checkbox("Load Scene", initial_value=False)
    scene_update_btn.on_update(on_scene_update_toggle)
    pull_bin_btn = server.gui.add_button("Pull Bin", color="green")
    pull_bin_btn.on_click(on_edge_sweep)
    grasp_btn = server.gui.add_button("Grasp", color="blue")
    grasp_btn.on_click(on_grasp)
    hose_btn = server.gui.add_button("Hose Picking", color="violet")
    hose_btn.on_click(on_hose_pick)
    refresh_btn = server.gui.add_button("Refresh Scene", color="orange")
    refresh_btn.on_click(on_refresh)

    print(f"\nInteractive Motion Planner running at http://localhost:{port}")
    print("  - Click 'Grasp' for approach-grasp-lift planning")
    print("Press Ctrl+C to exit.\n")

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__

class _GuiStream:
    """File-like object: writes to the original stream and to the GUI log."""
    def __init__(self, log, mirror):
        self._log, self._mirror = log, mirror
    def write(self, text):
        self._mirror.write(text)
        self._log.add(text)
        return len(text)
    def flush(self):
        self._mirror.flush()
    def __getattr__(self, name):          # isatty(), encoding, etc.
        return getattr(self._mirror, name)
    
class GuiLog:
    def __init__(self, server, max_lines=300, height_px=120):
        self._lines = collections.deque(maxlen=max_lines)
        self._partial = ""
        self._lock = threading.Lock()
        self._busy = False                # stops recursion if viser prints while we update
        self._height = height_px
        with server.gui.add_folder("Log"):
            # self._pause = server.gui.add_checkbox("Pause view (to scroll old logs)", initial_value=False)
            self._html = server.gui.add_html(self._wrap("(no messages yet)"))
            clear_btn = server.gui.add_button("Clear log")
        clear_btn.on_click(lambda _: self.clear())
        # self._pause.on_update(lambda _: self._refresh())

    def _wrap(self, body):
        return (f'<div style="height:{self._height}px; overflow-y:auto; overflow-x:hidden; '
                'font-family:monospace; font-size:11px; line-height:1.35; '
                'white-space:pre-wrap; word-break:break-word; padding:6px; '
                f'border:1px solid #8886; border-radius:4px;">{body}</div>')

    def add(self, text):
        if self._busy:
            return
        with self._lock:
            self._busy = True
            try:
                self._partial += text
                *done, self._partial = self._partial.split("\n")
                done = [l for l in done if l.strip()]
                if not done:
                    return
                stamp = time.strftime("%H:%M:%S")
                for l in done:
                    self._lines.append(f"{stamp}  {l}")
                self._render()
            finally:
                self._busy = False

    def clear(self):
        with self._lock:
            self._lines.clear()
            self._render(force=True)

    def _refresh(self):
        with self._lock:
            self._render(force=True)

    def _render(self, force=False):
        # if self._pause.value and not force:
        #     return
        # newest first, so the latest message is visible without scrolling
        body = html.escape("\n".join(reversed(self._lines))) or "(no messages yet)"
        self._html.content = self._wrap(body)

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Motion Planning with cuRobo",
    )
    parser.add_argument(
        "--mode",
        choices=["pose", "grasp", "all"],
        default="all",
        help="Which example to run (default: all)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run as self-test with assertions",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="Launch interactive Viser viewer with Move and Grasp buttons",
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="/home/sanna58/curobo/curobo/content/configs/robot/ur15_custom_gripper.yml",
        help="Robot config file (default: ur15_custom_gripper.yml)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="/home/sanna58/curobo/curobo/content/configs/scene/collision_test.yml",
        help="Scene config file (default: collision_test.yml)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser server port (default: 8080)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output files (default: ~/.cache/curobo/examples/motion_planning/)",
    )
    args = parser.parse_args()

    if args.visualize:
        interactive_motion_planning(
            robot_file=args.robot, scene_file=args.scene, port=args.port,
        )
        return

    output_dir = args.output_dir
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

        
if __name__ == "__main__":
    main()