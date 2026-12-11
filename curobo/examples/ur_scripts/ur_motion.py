"""Predictable UR motion layer: only moveJ and moveL, checked BEFORE the robot moves.

How a motion works
  1. IK and path sampling are done here, from the same URDF cuRobo used, so all
     poses (vision, scene, assets) stay in the same base frame as before.
  2. The sampled path is checked (reachability, joint jumps, floor, boxes).
     A failed check refuses the move. Nothing is ever re-planned around.
  3. moveJ is sent the joint target. moveL is sent getForwardKinematics(q_goal),
     so the controller ends exactly at q_goal with a straight TCP line.

All motions are asynchronous and are stopped by the same thread that started them.
"""
import math
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

UR_JOINT_ORDER = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                  "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
POLL_DT = 0.008


class Aborted(Exception):
    """E-stop or Refresh was pressed."""


class RobotFault(Exception):
    """Protective stop, lost connection, or the robot did not reach its target."""


def make_T(pos, wxyz):
    T = np.eye(4)
    T[:3, :3] = R.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
    T[:3, 3] = pos
    return T


def T_to_pos_wxyz(T):
    x, y, z, w = R.from_matrix(T[:3, :3]).as_quat()
    return np.array(T[:3, 3], dtype=float), np.array([w, x, y, z])


# --------------------------------------------------------------------------- kinematics
class Kinematics:
    def __init__(self, urdf_path, tool_link, base_link="base_link", flange_link="tool0"):
        root = ET.parse(urdf_path).getroot()
        self.parent_joint = {}
        for j in root.findall("joint"):
            origin, axis, limit = j.find("origin"), j.find("axis"), j.find("limit")
            T = np.eye(4)
            if origin is not None:
                T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
                T[:3, :3] = R.from_euler(
                    "xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
            self.parent_joint[j.find("child").get("link")] = {
                "name": j.get("name"), "type": j.get("type"), "T": T,
                "parent": j.find("parent").get("link"),
                "axis": np.array([float(v) for v in axis.get("xyz").split()])
                if axis is not None else np.array([1.0, 0.0, 0.0]),
                "limit": (float(limit.get("lower", -2 * math.pi)), float(limit.get("upper", 2 * math.pi)))
                if limit is not None else (-2 * math.pi, 2 * math.pi),
            }
        self.base_link = base_link
        self.chain = self._chain(tool_link)
        names = [j["name"] for j in self.chain]
        missing = [n for n in UR_JOINT_ORDER if n not in names]
        if missing:
            raise ValueError(f"joints {missing} are not between '{base_link}' and '{tool_link}'")
        limits = {j["name"]: j["limit"] for j in self.chain}
        self.lower = np.array([limits[n][0] for n in UR_JOINT_ORDER])
        self.upper = np.array([limits[n][1] for n in UR_JOINT_ORDER])

        self.tcp_offset = None      # flange -> tool, UR format [x, y, z, rx, ry, rz]
        if flange_link in self.parent_joint:
            zero = np.zeros(6)
            T = np.linalg.inv(self._walk(zero, self._chain(flange_link))[0]) @ self.fk(zero)
            self.tcp_offset = [*T[:3, 3], *R.from_matrix(T[:3, :3]).as_rotvec()]

    def _chain(self, link):
        chain = []
        while link != self.base_link:
            if link not in self.parent_joint:
                raise ValueError(f"link '{link}' is not connected to '{self.base_link}' in the URDF")
            chain.append(self.parent_joint[link])
            link = self.parent_joint[link]["parent"]
        return chain[::-1]

    def _walk(self, q, chain):
        """Returns (end transform, [(origin, axis) per UR joint], [points along the arm])."""
        T, axes, points = np.eye(4), {}, {}
        for j in chain:
            T = T @ j["T"]
            if j["name"] in UR_JOINT_ORDER:
                axes[j["name"]] = (T[:3, 3].copy(), T[:3, :3] @ j["axis"])
                points[j["name"]] = T[:3, 3].copy()
                M = np.eye(4)
                M[:3, :3] = R.from_rotvec(j["axis"] * q[UR_JOINT_ORDER.index(j["name"])]).as_matrix()
                T = T @ M
        return T, axes, points

    def fk(self, q):
        return self._walk(q, self.chain)[0]

    def check_points(self, q):
        """Named points used by the collision pre-check."""
        T, _, p = self._walk(q, self.chain)
        tcp = T[:3, 3]
        w3 = p["wrist_3_joint"]
        return {"elbow": p["elbow_joint"], "wrist_1": p["wrist_1_joint"], "wrist_2": p["wrist_2_joint"],
                "wrist_3": w3, "gripper": (w3 + tcp) / 2.0, "tcp": tcp}

    def ik(self, T_goal, q_near, iterations=150):
        """Damped least squares, seeded at q_near so the arm keeps its configuration.
        Deterministic: the same inputs always give the same answer. Returns None if unreachable."""
        rng = np.random.default_rng(0)
        q_near = np.array(q_near, dtype=float)
        seeds = [q_near] + [q_near + rng.uniform(-0.5, 0.5, 6) for _ in range(6)]
        for seed in seeds:
            q = seed.copy()
            for _ in range(iterations):
                T, axes, _ = self._walk(q, self.chain)
                err = np.concatenate([T_goal[:3, 3] - T[:3, 3],
                                      R.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()])
                if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                    # nearest equivalent angle inside the joint limits
                    q = q_near + (q - q_near + math.pi) % (2 * math.pi) - math.pi
                    q = np.where(q > self.upper, q - 2 * math.pi, q)
                    q = np.where(q < self.lower, q + 2 * math.pi, q)
                    return q
                J = np.zeros((6, 6))
                for i, n in enumerate(UR_JOINT_ORDER):
                    origin, axis = axes[n]
                    J[:3, i] = np.cross(axis, T[:3, 3] - origin)
                    J[3:, i] = axis
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
                q = q + dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
        return None


# --------------------------------------------------------------------------- motion
class Motion:
    def __init__(self, kin, cfg, get_obstacles, on_state, on_path, wait_for_step, log=print):
        """get_obstacles() -> [(part_name, T_world_box, dims)]; on_state(q) updates the viewer."""
        self.kin, self.cfg = kin, cfg
        self.get_obstacles, self.on_state = get_obstacles, on_state
        self.on_path, self.wait_for_step, self.log = on_path, wait_for_step, log
        self.stop = threading.Event()
        self.ctl = self.rcv = None
        self.speed_scale = float(cfg["motion"]["speed_scale"])
        self.contact = False
        self.q = np.radians(cfg["home_default"][:6])

    # ---- state ----
    @property
    def connected(self):
        return self.ctl is not None

    def joints(self):
        if self.connected:
            self.q = np.array(self.rcv.getActualQ(), dtype=float)
        return self.q.copy()

    def tool_T(self):
        return self.kin.fk(self.joints())

    def check_stop(self):
        if self.stop.is_set():
            raise Aborted()

    def sleep(self, seconds):
        if self.stop.wait(seconds):
            raise Aborted()

    def _check_robot_ok(self):
        if self.connected and (self.rcv.isProtectiveStopped() or self.rcv.isEmergencyStopped()):
            raise RobotFault("robot is in protective or emergency stop - clear it on the pendant")

    # ---- pre-checks ----
    def _collision(self, q, ignore):
        mode = self.cfg["safety"]["collision_check"]
        if mode == "off":
            return None
        radii = self.cfg["safety"]["radii"]
        pts = self.kin.check_points(q)
        if pts["tcp"][2] < self.cfg["safety"]["tcp_min_z"]:
            return f"TCP z={pts['tcp'][2]:.3f} is below tcp_min_z"
        for part, T, dims in self.get_obstacles():
            if part in ignore:
                continue
            for name, p in pts.items():
                local = T[:3, :3].T @ (p - T[:3, 3])
                outside = np.maximum(np.abs(local) - np.array(dims) / 2.0, 0.0)
                if np.linalg.norm(outside) < radii[name]:
                    return f"{name} would hit '{part}'"
        return None

    def _accept(self, path, ignore, label):
        """Check a joint path. Points already in collision at the start are tolerated
        until they leave, so the robot can always move out of a bin."""
        if np.any(path < self.kin.lower - 1e-6) or np.any(path > self.kin.upper + 1e-6):
            self.log(f"[check] {label}: joint limit exceeded")
            return False
        escaping = self._collision(path[0], ignore) is not None
        for q in path[1:]:
            hit = self._collision(q, ignore)
            if hit is None:
                escaping = False
            elif not escaping or hit != self._collision(path[0], ignore):
                self.log(f"[check] {label}: {hit}")
                if self.cfg["safety"]["collision_check"] == "block":
                    return False
                break
        return True

    def _joint_path(self, q0, q1):
        n = max(2, int(math.ceil(np.abs(q1 - q0).max() / math.radians(2.0))) + 1)
        return np.linspace(q0, q1, n)

    def _linear_path(self, q0, T_goal, label):
        T0 = self.kin.fk(q0)
        dist = np.linalg.norm(T_goal[:3, 3] - T0[:3, 3])
        angle = np.linalg.norm(R.from_matrix(T_goal[:3, :3] @ T0[:3, :3].T).as_rotvec())
        n = max(2, int(math.ceil(max(dist / 0.01, angle / math.radians(3.0)))) + 1)
        slerp = Slerp([0, 1], R.from_matrix(np.stack([T0[:3, :3], T_goal[:3, :3]])))
        path = [np.array(q0, dtype=float)]
        for s in np.linspace(0, 1, n)[1:]:
            T = np.eye(4)
            T[:3, 3] = T0[:3, 3] + s * (T_goal[:3, 3] - T0[:3, 3])
            T[:3, :3] = slerp(s).as_matrix()
            q = self.kin.ik(T, path[-1])
            if q is None:
                self.log(f"[check] {label}: straight line is not reachable at {np.round(T[:3, 3], 3)}")
                return None
            if np.abs(q - path[-1]).max() > math.radians(self.cfg["safety"]["max_linear_joint_step_deg"]):
                self.log(f"[check] {label}: joint jump on the line (near a singularity)")
                return None
            path.append(q)
        return np.array(path)

    # ---- planning (no motion) ----
    def plan_j(self, q_goal, q_start=None, ignore=(), label="moveJ"):
        q0 = self.joints() if q_start is None else q_start
        path = self._joint_path(q0, np.array(q_goal, dtype=float))
        return path if self._accept(path, ignore, label) else None

    def plan_j_pose(self, T_goal, q_start=None, ignore=(), label="moveJ"):
        q0 = self.joints() if q_start is None else q_start
        q = self.kin.ik(T_goal, q0)
        if q is None:
            self.log(f"[check] {label}: pose {np.round(T_goal[:3, 3], 3)} is unreachable")
            return None
        if np.degrees(np.abs(q - q0).max()) > self.cfg["safety"]["max_joint_travel_deg"]:
            self.log(f"[check] {label}: would swing a joint more than max_joint_travel_deg")
            return None
        return self.plan_j(q, q0, ignore, label)

    def plan_l(self, T_goal, q_start=None, ignore=(), label="moveL"):
        q0 = self.joints() if q_start is None else q_start
        path = self._linear_path(q0, T_goal, label)
        if path is None or not self._accept(path, ignore, label):
            return None
        return path

    # ---- public moves: return False if refused by a check ----
    def move_j(self, q_goal, ignore=(), label="moveJ", follow=None):
        self.check_stop()
        path = self.plan_j(q_goal, ignore=ignore, label=label)
        if path is None:
            return False
        self._run(path, False, label, follow)
        return True

    def move_j_pose(self, T_goal, ignore=(), label="moveJ", follow=None):
        self.check_stop()
        path = self.plan_j_pose(T_goal, ignore=ignore, label=label)
        if path is None:
            return False
        self._run(path, False, label, follow)
        return True

    def move_l(self, T_goal, ignore=(), label="moveL", follow=None, guard=False, speed=None):
        self.check_stop()
        path = self.plan_l(T_goal, ignore=ignore, label=label)
        if path is None:
            return False
        self._run(path, True, label, follow, guard, speed)
        return True

    # ---- execution ----
    def _run(self, path, linear, label, follow=None, guard=False, speed=None):
        self.on_path([self.kin.fk(q)[:3, 3] for q in path])
        self.wait_for_step(label)
        self.check_stop()
        self._check_robot_ok()
        self.contact = False
        m = self.cfg["motion"]
        k = max(0.05, min(1.0, self.speed_scale))
        v = (speed or m["linear_speed"]) * k if linear else m["joint_speed"] * k
        a = m["linear_acc"] if linear else m["joint_acc"]
        if self.connected:
            self._run_robot(path, linear, v, a, guard)
        else:
            self._run_sim(path, linear, v, follow)
        q = self.joints()
        self.on_state(q)
        if follow:
            follow(self.kin.fk(q))

    def _run_sim(self, path, linear, v, follow):
        pts = np.array([self.kin.fk(q)[:3, 3] for q in path])
        if linear:
            duration = np.linalg.norm(pts[-1] - pts[0]) / v
        else:
            duration = np.abs(path[-1] - path[0]).max() / v
        duration = max(duration, 0.05) / self.cfg["motion"].get("sim_time_factor", 1.0)
        n = max(2, int(duration / 0.02))
        for s in np.linspace(0, len(path) - 1, n):
            self.check_stop()
            i = min(int(s), len(path) - 2)
            self.q = path[i] + (s - i) * (path[i + 1] - path[i])
            self.on_state(self.q)
            if follow:
                follow(self.kin.fk(self.q))
            time.sleep(duration / n)
        self.q = path[-1].copy()

    def _running(self):
        if hasattr(self.ctl, "getAsyncOperationProgressEx"):
            return self.ctl.getAsyncOperationProgressEx().isAsyncOperationRunning()
        return self.ctl.getAsyncOperationProgress() >= 0

    def _halt(self, linear, decel=None):
        if linear:
            self.ctl.stopL(decel or 2.0)
        else:
            self.ctl.stopJ(decel or 3.0)

    def _run_robot(self, path, linear, v, a, guard):
        q_goal = [float(x) for x in path[-1]]
        f = self.cfg["force"]
        baseline = None
        if guard:
            try:
                self.ctl.zeroFtSensor()
                self.sleep(0.2)
            except Aborted:
                raise
            except Exception as e:
                self.log(f"[force] zeroFtSensor failed (using baseline only): {e}")
            samples = []
            for _ in range(f["baseline_samples"]):
                samples.append(self.rcv.getActualTCPForce()[:3])
                self.sleep(0.01)
            baseline = np.mean(samples, axis=0)

        self.check_stop()
        if linear:
            if self.kin.tcp_offset is not None:
                pose = self.ctl.getForwardKinematics(q_goal, [float(x) for x in self.kin.tcp_offset])
            else:
                pose = self.ctl.getForwardKinematics(q_goal)
            ok = self.ctl.moveL(pose, v, a, True)
        else:
            ok = self.ctl.moveJ(q_goal, v, a, True)
        if not ok:
            raise RobotFault("the controller rejected the motion command")

        start = time.time()
        hits = dev_hits = 0
        max_f = max_dev = 0.0
        while True:
            if self.stop.is_set():
                self._halt(linear)
                raise Aborted()
            self._check_robot_ok()
            q = np.array(self.rcv.getActualQ())
            self.q = q
            self.on_state(q)
            if guard and time.time() - start > f["ignore_s"]:
                force = np.linalg.norm(np.array(self.rcv.getActualTCPForce()[:3]) - baseline)
                dev = np.abs(np.array(self.rcv.getTargetQ()) - q).max()
                max_f, max_dev = max(max_f, force), max(max_dev, dev)
                hits = hits + 1 if force > f["threshold_n"] else 0
                dev_hits = dev_hits + 1 if dev > f["joint_deviation_rad"] else 0
                if (force > f["hard_limit_n"] or hits >= f["consecutive"]
                        or dev_hits >= f["deviation_consecutive"]):
                    self._halt(True, f["stop_decel"])
                    self.contact = True
                    self.log(f"[force] contact: |F|={force:.1f} N, joint dev {dev:.4f} rad - stopped")
                    return
            if time.time() - start > 0.2 and not self._running():
                break
            time.sleep(POLL_DT)

        err = np.abs(np.array(self.rcv.getActualQ()) - path[-1]).max()
        if err > 0.03:
            raise RobotFault(f"robot stopped {math.degrees(err):.1f} deg short of its target")
        if guard:
            self.log(f"[force] no contact: max force {max_f:.1f} N, max joint dev {max_dev:.4f} rad")
