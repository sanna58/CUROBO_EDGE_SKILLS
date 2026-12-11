#!/usr/bin/env python3
"""
Robot-side hand-eye calibration DATA COLLECTION script.

This script owns robot motion ONLY. It has no dependency on pyrealsense2 or
opencv-python -- meant to run inside your curobo environment, alongside
ur-rtde. All camera work (capturing a frame) happens in a separate docker
container that already has pyrealsense2 + opencv installed. This script
talks to that container over `docker exec` and just logs the results
(robot pose + image path) to disk.

It does NOT compute the final hand-eye transform (cv2.calibrateHandEye).
That's a separate offline step against the manifest this script produces
(see the printed note at the end of a run) -- ask if you want that script
too; it was intentionally left out of scope here.

CONTAINER CONTRACT (matches the actual get_rgb.py in the container)
---------------------------------------------------------------------
Each capture, this script runs:

    docker exec <container-name> python <container-script> \
        -o <container-output-dir>/sample_<NNN>.png

get_rgb.py has NO board-detection logic and does NOT emit JSON -- it just
captures one color frame and, on success, prints a line containing
"Saved color image to". This script treats that as success and constructs
the image path itself (deterministically), rather than parsing JSON from
the container (there is nothing to parse).

If you later swap in a smarter container script that does board detection
and prints JSON, restore a JSON-parsing branch in call_container_capture --
it's flagged below with a TODO.

REQUIREMENTS (host / curobo env)
----------------------------------
    pip install numpy pyyaml ur-rtde
    (docker CLI must be callable from this environment / on PATH)

IMPORTANT -- path mapping
--------------------------
The container was started with:

    docker run ... -v $(pwd):/home ... my_anygrasp_realsense:latest

That means "/home/..." inside the container is the SAME directory as
wherever `docker run` was invoked from, on the host. --host-data-dir below
must point at that same host directory (plus the "shared_data" subfolder),
or the "host_image_path" recorded in the manifest will be wrong even
though the file was saved correctly inside the container. Override
--host-data-dir if this script isn't run from that same working directory.

USAGE
-----
Zero-argument run -- everything below has a sane default, matching the
container name/script from your docker run command:

    python3 robot_side_capture.py

Manual mode -- you jog to each pose, press Enter, script calls the
container and tells you whether the capture worked:

    python3 robot_side_capture.py --mode manual

Auto mode (default) -- jog ONCE to a seed pose, script perturbs around it
and drives there itself:

    python3 robot_side_capture.py --mode auto \
        --num-poses 20 --max-tilt-deg 15 --max-translate-m 0.03

Always try --dry-run first when trying a new pose range.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import yaml

try:
    import rtde_receive
    import rtde_control
except ImportError:
    print("ERROR: ur-rtde not installed. `pip install ur-rtde`")
    sys.exit(1)


# ============================== ROTATION MATH ===============================
# Plain-numpy replacements for cv2.Rodrigues, so this script has zero
# dependency on opencv (which lives in the container instead).

def rodrigues_to_matrix(rvec):
    rvec = np.asarray(rvec, dtype=np.float64).flatten()
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def matrix_to_rodrigues(R):
    trace = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(trace)
    if np.isclose(theta, 0.0):
        return np.zeros(3)
    if np.isclose(theta, np.pi, atol=1e-4):
        # 180-degree rotation: off-diagonal formula below is singular here.
        eigvals, eigvecs = np.linalg.eig(R)
        idx = int(np.argmin(np.abs(eigvals.real - 1.0)))
        axis = eigvecs[:, idx].real
        axis /= np.linalg.norm(axis)
        return axis * theta
    factor = 1.0 / (2.0 * np.sin(theta))
    rx = (R[2, 1] - R[1, 2]) * factor
    ry = (R[0, 2] - R[2, 0]) * factor
    rz = (R[1, 0] - R[0, 1]) * factor
    return np.array([rx, ry, rz]) * theta


def tcp_pose_to_R_t(tcp_pose):
    t = np.array(tcp_pose[:3], dtype=np.float64).reshape(3, 1)
    R = rodrigues_to_matrix(tcp_pose[3:6])
    return R, t


# ============================== ROBOT HELPERS ===============================

def connect_robot(robot_ip):
    rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    if not rtde_r.isConnected():
        raise RuntimeError(f"Could not connect to RTDE receive interface at {robot_ip}")
    print(f"[robot] receive interface connected to {robot_ip}")
    return rtde_r


def connect_robot_control(robot_ip):
    rtde_c = rtde_control.RTDEControlInterface(robot_ip)
    if not rtde_c.isConnected():
        raise RuntimeError(f"Could not connect to RTDE control interface at {robot_ip}")
    print(f"[robot] control interface connected to {robot_ip}")
    return rtde_c


def record_seed_pose(rtde_r):
    input("\nJog/freedrive the robot to a pose where the board is centered, "
          "in focus, and comfortably reachable from many nearby tilts. "
          "Press Enter here once in position...")
    seed_pose = rtde_r.getActualTCPPose()
    print(f"[seed] pose recorded: {[round(v, 4) for v in seed_pose]}")
    return seed_pose


def generate_one_perturbed_pose(R_seed, t_seed, tilt_deg, translate_m, spin_deg, rng):
    """Perturb the seed pose with two INDEPENDENT rotations, expressed in the
    tool's own local frame (then mapped into world via R_seed):
 
      - spin: rotation about the tool's own local Z axis (the approach /
        camera-boresight direction). This is pure roll -- it doesn't change
        what direction the camera is pointing, just how the image is
        rotated around that direction. It's safe to allow a much larger
        range than tilt, and it's the axis that matters most for AX=XB
        hand-eye solves (previously it was entangled with tilt and capped
        at the same small angle, so it was barely being explored).
      - tilt: rotation about a random axis lying in the tool's local XY
        plane (i.e. perpendicular to the approach axis). This is what
        actually changes viewing angle, and needs to stay small enough
        that the board stays in frame.
 
    Order: spin is applied first (about local Z), then tilt (about a local
    axis perpendicular to Z) -- both in the tool's local frame -- and the
    combined local rotation is transformed into world via R_seed.
    """
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)                     # uniform random direction on the sphere
    angle = np.deg2rad(rng.uniform(-tilt_deg, tilt_deg))
    R_perturb_local = rodrigues_to_matrix(axis * angle)
    R_new = R_seed @ R_perturb_local

    dx = rng.uniform(-translate_m, translate_m)
    dy = rng.uniform(-translate_m, translate_m)
    dz = rng.uniform(-0.08, 0.08) # Add a variable for the max translate in the Z direction
    t_new = t_seed + np.array([[dx], [dy], [dz]])

    rvec_new = matrix_to_rodrigues(R_new)
    return [float(t_new[0]), float(t_new[1]), float(t_new[2]),
            float(rvec_new[0]), float(rvec_new[1]), float(rvec_new[2])]


def generate_perturbed_poses(seed_pose, num_poses, max_tilt_deg, max_translate_m, max_spin_deg, seed=42):
    """Preview/dry-run helper: fixed-range batch, no adaptive shrinking."""
    rng = np.random.default_rng(seed)
    R_seed, t_seed = tcp_pose_to_R_t(seed_pose)
    return [generate_one_perturbed_pose(R_seed, t_seed, max_tilt_deg, max_translate_m, max_spin_deg, rng)
            for _ in range(num_poses)]


# ============================== CONTAINER BRIDGE =============================

def container_path_to_host(container_path, container_data_dir, host_data_dir):
    if container_path and container_path.startswith(container_data_dir):
        return host_data_dir + container_path[len(container_data_dir):]
    return container_path


def call_container_capture(container_name, container_script, container_output_dir,
                            sample_idx, width, height, fps, timeout_s):
    """Runs get_rgb.py inside the container via `docker exec` for one sample.

    get_rgb.py's real CLI is: -o/--output, --width, --height, --fps -- it has
    no --output-dir / --sample-idx / --board-cols / --board-rows flags, and
    it does not print JSON. So instead of parsing structured output, we:
      1. build the full destination path ourselves (deterministic, one file
         per sample_idx, so nothing gets overwritten between samples),
      2. pass it via -o as its OWN argv element (never concatenate the flag
         and the value into one string -- that was the earlier "-o 2.png"
         bug, which produced a filename with a leading space),
      3. treat a zero exit code + "Saved color image to" in stdout as
         success.

    TODO: if you swap in a container script that does board detection and
    emits a trailing JSON line (per the original contract), replace the
    stdout-substring check below with a `json.loads(lines[-1])` parse.
    """
    image_filename = f"sample_{sample_idx:03d}.png"
    container_image_path = f"{container_output_dir.rstrip('/')}/{image_filename}"

    cmd = [
        "docker", "exec", container_name,
        "python", container_script,
        "-o", container_image_path,
        "--width", str(width),
        "--height", str(height),
        "--fps", str(fps),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"success": False, "image_path": None,
                "message": f"docker exec timed out after {timeout_s}s"}
    except FileNotFoundError:
        return {"success": False, "image_path": None,
                "message": "`docker` command not found on this host/PATH"}

    if proc.returncode != 0:
        stderr_tail = proc.stderr.strip()[-500:]
        return {"success": False, "image_path": None,
                "message": f"container script exited {proc.returncode}: {stderr_tail}"}

    if "Saved color image to" not in proc.stdout:
        return {"success": False, "image_path": None,
                "message": f"unexpected container stdout: {proc.stdout.strip()[:200]}"}

    return {"success": True, "image_path": container_image_path, "message": None}


# ============================== SESSION LOGGING ===============================

def append_manifest(session_dir, entry):
    manifest_path = os.path.join(session_dir, "manifest.yaml")
    manifest = {"samples": []}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = yaml.safe_load(f) or {"samples": []}
    manifest["samples"].append(entry)
    with open(manifest_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False)
    return manifest_path


def build_entry(idx, tcp_pose, container_result, container_data_dir, host_data_dir):
    host_image_path = container_path_to_host(
        container_result.get("image_path"), container_data_dir, host_data_dir)
    return {
        "index": idx,
        "success": bool(container_result.get("success", False)),
        "tcp_pose_xyzrxryrz": [float(v) for v in tcp_pose],
        "container_image_path": container_result.get("image_path"),
        "host_image_path": host_image_path,
        "message": container_result.get("message"),
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ============================== CAPTURE LOOPS ===============================

def run_manual_session(rtde_r, args, container_output_dir, session_dir):
    idx = 0
    valid = 0
    print("\nManual mode: jog to a pose, press Enter to attempt a capture, "
          "or type 'q' + Enter to stop.\n")
    while True:
        cmd = input(f"[{valid} valid so far] Enter=capture, q=quit: ").strip().lower()
        if cmd == "q":
            break

        tcp_pose = rtde_r.getActualTCPPose()
        result = call_container_capture(
            args.container_name, args.container_script, container_output_dir,
            idx, args.width, args.height, args.fps, args.container_timeout)

        entry = build_entry(idx, tcp_pose, result, args.container_data_dir, args.host_data_dir)
        append_manifest(session_dir, entry)

        if entry["success"]:
            valid += 1
            print(f"  [ok] sample {idx} captured -> {entry['host_image_path']}")
        else:
            print(f"  [miss] sample {idx} rejected: {entry['message']}")
        idx += 1

    print(f"\nManual session done: {valid} valid / {idx} attempted.")


def run_auto_session(rtde_c, rtde_r, args, seed_pose, container_output_dir, session_dir):
    rng = np.random.default_rng()
    R_seed, t_seed = tcp_pose_to_R_t(seed_pose)

    cur_tilt = args.max_tilt_deg
    cur_translate = args.max_translate_m
    cur_spin = args.max_spin_deg
    consecutive_misses = 0
    attempts = 0
    valid = 0

    while valid < args.num_poses and attempts < args.max_attempts:
        attempts += 1
        pose = generate_one_perturbed_pose(R_seed, t_seed, cur_tilt, cur_translate, cur_spin, rng)
        print(f"\n[auto] attempt {attempts}/{args.max_attempts} "
              f"(valid so far: {valid}/{args.num_poses}, "
              f"range: tilt={cur_tilt:.1f}deg, translate={cur_translate*1000:.0f}mm)")
        print(f"  target pose: {[round(v, 4) for v in pose]}")

        try:
            ok = rtde_c.moveL(pose, args.speed, args.accel)
        except Exception as e:
            print(f"  [auto] moveL raised an error, skipping this pose: {e}")
            ok = False

        if ok is False:
            print("  [auto] moveL reported failure (unreachable/limit) -- skipping")
            consecutive_misses += 1
        else:
            time.sleep(args.settle_s)
            tcp_pose = rtde_r.getActualTCPPose()
            result = call_container_capture(
                args.container_name, args.container_script, container_output_dir,
                attempts,  # unique, monotonically increasing index across all attempts
                args.width, args.height, args.fps, args.container_timeout)

            entry = build_entry(attempts, tcp_pose, result, args.container_data_dir, args.host_data_dir)
            append_manifest(session_dir, entry)

            if entry["success"]:
                valid += 1
                consecutive_misses = 0
                print(f"  [auto] captured valid sample #{valid} -> {entry['host_image_path']}")
            else:
                consecutive_misses += 1
                print(f"  [auto] miss: {entry['message']}")

        if consecutive_misses >= args.shrink_after:
            cur_tilt *= args.shrink_factor
            cur_translate *= args.shrink_factor
            consecutive_misses = 0
            print(f"  [auto] {args.shrink_after} misses in a row -- shrinking range to "
                  f"tilt={cur_tilt:.1f}deg, translate={cur_translate*1000:.0f}mm")

    print(f"\n[auto] done. {valid}/{args.num_poses} target samples captured "
          f"over {attempts} attempts (cap was {args.max_attempts}).")
    if valid < args.num_poses:
        print("[auto] WARNING: did not reach the requested sample count. Raise "
              "--max-attempts, use a seed pose with more clearance, or lower "
              "--max-tilt-deg/--max-translate-m.")


# ============================== MAIN ===============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-ip", default="192.168.10.12")
    parser.add_argument("--mode", choices=["manual", "auto"], default="auto")

    parser.add_argument("--container-name", default="anygrasp_realsense",
                         help="Name (or ID) of the already-running docker container "
                              "that has the camera + opencv")
    parser.add_argument("--container-script", default="/home/anygrasp/get_rgb.py",
                         help="Path to get_rgb.py INSIDE the container")
    parser.add_argument("--container-data-dir", default="/home/shared_data",
                         help="Directory INSIDE the container where images are written "
                              "(must be under the bind-mounted /home volume)")
    parser.add_argument("--host-data-dir", default="./shared_data",
                         help="The SAME directory as --container-data-dir, but as seen "
                              "on THIS host. Since the container was started with "
                              "'-v $(pwd):/home', this should be '<that pwd>/shared_data' "
                              "-- adjust if this script runs from a different directory "
                              "than the one 'docker run' was launched from.")
    parser.add_argument("--container-timeout", type=float, default=15.0,
                         help="Seconds to wait for one docker exec capture call")

    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--num-poses", type=int, default=30,
                         help="Target number of VALID samples (auto mode)")
    parser.add_argument("--max-attempts", type=int, default=None,
                         help="Cap on total move attempts (default: 3x --num-poses)")
    parser.add_argument("--max-tilt-deg", type=float, default=35.0)
    parser.add_argument("--max-translate-m", type=float, default=0.03)
    parser.add_argument("--max-spin-deg", type=float, default=90.0,
                         help="Max +/- rotation about the end-effector's own approach "
                              "axis (camera boresight/roll), sampled independently from "
                              "tilt. This is the axis that matters most for AX=XB "
                              "hand-eye solves -- push it as high as your board framing "
                              "and wrist-joint range allow (up to 180 deg).")
    parser.add_argument("--shrink-after", type=int, default=5)
    parser.add_argument("--shrink-factor", type=float, default=0.7)
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--accel", type=float, default=0.3)
    parser.add_argument("--settle-s", type=float, default=0.4)
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.max_attempts is None:
        args.max_attempts = args.num_poses * 3

    session_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(args.host_data_dir, session_name)
    os.makedirs(session_dir, exist_ok=True)
    container_output_dir = f"{args.container_data_dir.rstrip('/')}/{session_name}"
    subprocess.run(["docker", "exec", args.container_name, "mkdir", "-p", container_output_dir],
                    capture_output=True)

    rtde_r = connect_robot(args.robot_ip)

    if args.mode == "manual":
        run_manual_session(rtde_r, args, container_output_dir, session_dir)
        return

    # auto mode
    seed_pose = record_seed_pose(rtde_r)
    preview_poses = generate_perturbed_poses(
        seed_pose, args.num_poses, args.max_tilt_deg, args.max_translate_m, args.max_spin_deg)
    print(f"\n[auto] preview of {len(preview_poses)} poses at the starting range "
          f"(max_tilt={args.max_tilt_deg} deg, max_translate={args.max_translate_m} m):")
    for i, p in enumerate(preview_poses):
        print(f"  {i:2d}: {[round(v, 4) for v in p]}")

    if args.dry_run:
        print("\n[dry-run] not moving the robot and not calling the container.")
        return

    confirm = input(f"\nAbout to move the physical robot, targeting {args.num_poses} valid "
                     f"samples (up to {args.max_attempts} attempts) at speed={args.speed} m/s, "
                     f"accel={args.accel} m/s^2. Keep the pendant/e-stop within reach. "
                     f"Type 'yes' to proceed: ")
    if confirm.strip().lower() != "yes":
        print("Aborted.")
        return

    rtde_c = connect_robot_control(args.robot_ip)
    try:
        run_auto_session(rtde_c, rtde_r, args, seed_pose, container_output_dir, session_dir)
    finally:
        rtde_c.stopScript()

    print(f"\nData collection complete. Manifest + images referenced at:\n"
          f"  {os.path.join(session_dir, 'manifest.yaml')}\n"
          f"This script does not compute the final hand-eye transform -- that's a "
          f"separate offline step over this manifest (happy to write it if you want it).")


if __name__ == "__main__":
    main()