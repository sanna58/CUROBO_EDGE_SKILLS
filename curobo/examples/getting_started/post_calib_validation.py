"""
UR Robot Pick-and-Lift using a pose read from a YAML file produced by a
dockerized vision script.

Pipeline:
    1. Run the vision detection script inside its docker container
       (via `docker exec`). That script writes a YAML file (containing
       center_pixel, camera_point, tcp_pose, etc.) somewhere inside the
       container's filesystem.
    2. Pull that YAML file out of the container with `docker cp` (unless
       it already lives on a path shared with the host - see
       YAML_ALREADY_ON_HOST below).
    3. Parse the YAML and read the `tcp_pose` key: [x, y, z, rx, ry, rz]
       (UR-native pose: rx,ry,rz is a rotation VECTOR / axis-angle in
       radians, already in the robot base frame thanks to your
       camera->hand calibration).
    4. Connect to the UR robot over RTDE.
    5. Move: home -> pre-grasp (above object) -> open gripper ->
       object pose -> close gripper -> lift back to pre-grasp.

Requirements:
    pip install ur_rtde pyyaml
    Docker CLI available on PATH and this venv's user has permission
    to run `docker exec` / `docker cp` against the target container.

Adjust the CONFIG block below for your setup.
"""

import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

import yaml

import rtde_control
import rtde_receive
import robotiq_gripper


# ----------------------------------------------------------------------
# CONFIG - edit these for your setup
# ----------------------------------------------------------------------

ROBOT_IP = "192.168.10.12"          # UR controller IP

DOCKER_CONTAINER_NAME = "anygrasp_realsense"     # `docker ps` name/ID
DOCKER_SCRIPT_CMD = ["python3", "/home/anygrasp/get_yellow_thing.py", "--one-shot"]  # cmd run inside container

# Path to the YAML file the vision script writes, AS SEEN INSIDE THE
# CONTAINER. Adjust to match wherever get_yellow_thing.py actually saves it.
DOCKER_YAML_PATH = "/home/anygrasp/yellow_thing_pose.yaml"

# If the container's filesystem is bind-mounted into this host (i.e. the
# above path is also directly readable/visible from this venv), set this
# to True and put the equivalent host path in HOST_YAML_PATH to skip the
# `docker cp` step entirely. Otherwise leave False and docker cp is used.
YAML_ALREADY_ON_HOST = True
HOST_YAML_PATH = "/home/sanna58/anygrasp/yellow_thing_pose.yaml"   # only used if YAML_ALREADY_ON_HOST=True

POSE_IS_RELATIVE_TO_TCP = True

# How far above the object (meters, along tool/world Z) to stage before
# descending onto it. Adjust based on your part geometry / clearance.
PRE_GRASP_OFFSET_Z = 0.10   # 10 cm above the object pose

# Motion parameters
JOINT_SPEED = 1.05      # rad/s, for moveJ
JOINT_ACCEL = 1.4       # rad/s^2, for moveJ
LIN_SPEED = 0.05        # m/s, for moveL  (slow down for delicate parts)
LIN_ACCEL = 0.5         # m/s^2, for moveL

HOME_POSE = [-0.715, -0.407, 0.483, 2.65, -1.679, 0.019]

# ----------------------------------------------------------------------
# Vision: run the docker script, then pull + parse the resulting YAML
# ----------------------------------------------------------------------

def run_vision_script(container_name, script_cmd):
    """Runs the vision script inside the docker container via `docker exec`."""
    cmd = ["docker", "exec", container_name] + script_cmd

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Vision script failed inside container '{container_name}'.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    print(result.stdout.strip())


def fetch_yaml_from_container(container_name, container_path):
    """
    Copies the YAML file out of the docker container to a local temp file
    and returns the local path.
    """
    local_path = Path(tempfile.gettempdir()) / f"{container_name}_pose.yaml"

    cmd = ["docker", "cp", f"{container_name}:{container_path}", str(local_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

    if result.returncode != 0:
        raise RuntimeError(
            f"docker cp failed for '{container_name}:{container_path}'.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    return local_path


def parse_tcp_pose_from_yaml(yaml_path):
    """
    Reads the YAML file and returns the tcp_pose entry as
    [x, y, z, rx, ry, rz] (floats).
    """
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or "tcp_pose" not in data:
        raise KeyError(f"'tcp_pose' key not found in {yaml_path}: {data!r}")

    pose = [float(v) for v in data["tcp_pose"]]

    if len(pose) != 6:
        raise ValueError(f"Expected a 6-element tcp_pose, got {len(pose)}: {pose}")

    return pose  # [x, y, z, rx, ry, rz]


def get_object_pose_from_docker(container_name, script_cmd, container_yaml_path):
    """
    Runs the vision script inside the container, retrieves the YAML file it
    produced, and returns the parsed tcp_pose as [x, y, z, rx, ry, rz].
    """
    run_vision_script(container_name, script_cmd)

    if YAML_ALREADY_ON_HOST:
        yaml_path = HOST_YAML_PATH
    else:
        yaml_path = fetch_yaml_from_container(container_name, container_yaml_path)

    return parse_tcp_pose_from_yaml(yaml_path)

# ----------------------------------------------------------------------
# Pose math: UR-style [x,y,z,rx,ry,rz] (axis-angle) <-> 4x4 transforms
# ----------------------------------------------------------------------
 
def rotvec_to_matrix(rotvec):
    """Axis-angle rotation vector -> 3x3 rotation matrix (Rodrigues' formula)."""
    rotvec = np.asarray(rotvec, dtype=float)
    theta = np.linalg.norm(rotvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rotvec / theta
    K = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0],
    ])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
 
 
def matrix_to_rotvec(R):
    """3x3 rotation matrix -> axis-angle rotation vector."""
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0))
    if theta < 1e-12:
        return np.zeros(3)
    if np.isclose(theta, np.pi):
        # Near-180deg case: extract axis from the symmetric part.
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0, None))
        # Fix signs using off-diagonal terms.
        axis[0] *= np.sign(R[2, 1] - R[1, 2]) or 1
        axis[1] *= np.sign(R[0, 2] - R[2, 0]) or 1
        axis[2] *= np.sign(R[1, 0] - R[0, 1]) or 1
        axis = axis / np.linalg.norm(axis)
        return axis * theta
    rx = (R[2, 1] - R[1, 2]) / (2 * np.sin(theta))
    ry = (R[0, 2] - R[2, 0]) / (2 * np.sin(theta))
    rz = (R[1, 0] - R[0, 1]) / (2 * np.sin(theta))
    return np.array([rx, ry, rz]) * theta
 
 
def pose_to_matrix(pose):
    """[x,y,z,rx,ry,rz] -> 4x4 homogeneous transform."""
    pose = np.asarray(pose, dtype=float)
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(pose[3:6])
    T[:3, 3] = pose[:3]
    return T
 
 
def matrix_to_pose(T):
    """4x4 homogeneous transform -> [x,y,z,rx,ry,rz]."""
    rotvec = matrix_to_rotvec(T[:3, :3])
    return [T[0, 3], T[1, 3], T[2, 3], rotvec[0], rotvec[1], rotvec[2]]
 
 
def transform_tcp_relative_pose_to_base(tcp_relative_pose, current_tcp_pose_base):
    """
    Given an object pose expressed relative to the robot's current TCP frame,
    and the robot's current TCP pose expressed in the base frame, return the
    object pose expressed in the base frame:
 
        T_base_object = T_base_tcp @ T_tcp_object
    """
    T_base_tcp = pose_to_matrix(current_tcp_pose_base)
    T_tcp_object = pose_to_matrix(tcp_relative_pose)
    T_base_object = T_base_tcp @ T_tcp_object
    return matrix_to_pose(T_base_object)

# ----------------------------------------------------------------------
# Robot pick-and-lift routine
# ----------------------------------------------------------------------

def pre_grasp_pose(object_pose, offset_z=PRE_GRASP_OFFSET_Z):
    """Same position/orientation as the object, but raised along world Z."""
    pose = list(object_pose)
    pose[2] += offset_z
    return pose


def run_pick(object_pose):

    rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
    rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    rtde_gripper = robotiq_gripper.RobotiqGripper()
    rtde_gripper.connect(ROBOT_IP,63352)
    


    try:
        if POSE_IS_RELATIVE_TO_TCP:
            print(f"Object pose wrt tcp: {object_pose}")
            current_tcp_pose = rtde_r.getActualTCPPose()
            target = rtde_c.poseTrans(current_tcp_pose, object_pose)
            object_pose = transform_tcp_relative_pose_to_base(
                object_pose, current_tcp_pose
            )

        above_pose = pre_grasp_pose(target)

        drop_pose= [-0.785, -0.232, 0.164, 1.232, -2.893, 0.020]
        drop_above_pose = pre_grasp_pose(drop_pose)

        print("Moving (linear) to home:")
        rtde_c.moveL(HOME_POSE, LIN_SPEED, LIN_ACCEL)

        print("Opening gripper before approach...")
        rtde_gripper.move_and_wait_for_pos(0, 255, 255)  # Open gripper to grasp the object

        print(f"Moving (linear) to pre-grasp pose: {above_pose}")
        rtde_c.moveL(above_pose, LIN_SPEED, LIN_ACCEL)

        print(f"Moving (linear) down to object pose: {object_pose}")
        rtde_c.moveL(object_pose, LIN_SPEED, LIN_ACCEL)

        print("Closing gripper...")
        rtde_gripper.move_and_wait_for_pos(255, 255, 255)

        print(f"Lifting back to pre-grasp pose: {above_pose}")
        rtde_c.moveL(above_pose, LIN_SPEED, LIN_ACCEL)

        print(f"Moving (linear) above drop pose: {drop_above_pose}")
        rtde_c.moveL(drop_above_pose, LIN_SPEED, LIN_ACCEL)

        print(f"Moving (linear) down to drop pose: {drop_pose}")
        rtde_c.moveL(drop_pose, LIN_SPEED, LIN_ACCEL)

        print("Opening gripper for dropping...")
        rtde_gripper.move_and_wait_for_pos(0, 255, 255)

        print(f"Moving (linear) above drop pose: {drop_above_pose}")
        rtde_c.moveL(drop_above_pose, LIN_SPEED, LIN_ACCEL)

        print("Moving (linear) to home:")
        rtde_c.moveL(HOME_POSE, LIN_SPEED, LIN_ACCEL)

        print("Pick sequence complete.")

    finally:
        rtde_c.servoStop()
        pass


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    try:
        object_pose = get_object_pose_from_docker(
            DOCKER_CONTAINER_NAME, DOCKER_SCRIPT_CMD, DOCKER_YAML_PATH
        )
    except Exception as exc:
        print(f"Failed to get object pose: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        run_pick(object_pose)
    except Exception as exc:
        print(f"Pick routine failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()