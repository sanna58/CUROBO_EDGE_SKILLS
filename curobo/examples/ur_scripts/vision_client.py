"""vision_client.py - talks to the bin-picking vision service over ZMQ and returns the best grasp pose."""
import threading
from typing import Optional

import numpy as np
import zmq
from scipy.spatial.transform import Rotation as R

VISION_ADDR = "tcp://localhost:5556"
DETECT_TIMEOUT_MS = 3000000 # change this to a safe limit
POSE_KEY = "best_grasp_xyzrxryrz"   # change this if the service renames the key once it returns the base frame
GRASPS_KEY = "grasps_xyzrxryrz"
MAX_GRASP_CANDIDATES = 3

BIN_SERVICE = "pull_bin"                 # service name sent to the vision service
BIN_POSE_KEY = "bin_center_xyzrxryrz"              # TODO: set to the key the service uses in its reply

LATCH_SERVICE = "pull_bin"            # TODO: service name the vision service expects
LATCH_POSE_KEY = "latch_xyzrxryrz"                # TODO: key in the reply; 3 values [x,y,z] or 6 values [x,y,z,rx,ry,rz]

HOSE_CUBOIDS_SERVICE = "get_hose_cuboids"
class VisionClient:
    """REQ/REP client. A REQ socket is unusable after a timeout, so it is recreated."""

    def __init__(self, addr=VISION_ADDR, timeout_ms=DETECT_TIMEOUT_MS):
        self.addr, self.timeout_ms = addr, timeout_ms
        self.ctx = zmq.Context.instance()
        self.sock = None
        self.lock = threading.Lock()
        self.warmed = False
        self.warm_lock = threading.Lock()

    def _connect(self):
        if self.sock is not None:
            self.sock.close(linger=0)
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(zmq.SNDTIMEO, 5000)
        self.sock.connect(self.addr)

    def request(self, service: str, **params) -> dict:
        with self.lock:
            if self.sock is None:
                self._connect()
            try:
                self.sock.send_json({"service": service, **params})
                # self.sock.send_json({"service": service})
                return self.sock.recv_json()
            except zmq.Again:
                self._connect()
                raise TimeoutError(f"vision service '{service}' did not answer in {self.timeout_ms} ms")

    def warm_up(self):
        with self.warm_lock:
            if not self.warmed:
                print("[vision] warming up...")
                # print(f"[vision] warm-up reply: {self.request('warm-up')}")
                self.warmed = True


_client = VisionClient()


def warm_up():
    _client.warm_up()

def detect_best_grasp(T_base_tcp: Optional[np.ndarray] = None) -> Optional[dict]:
    """Trigger bin-picking. The service returns the grasp relative to the TCP.
    If T_base_tcp (4x4, tool pose in the robot base frame at capture time) is given,
    the result is converted to the base frame. Returns {"x","y","z","qw","qx","qy","qz"} or None."""
    _client.warm_up()
    reply = _client.request("bin-picking")
    if reply.get("status") != "ok":
        print(f"[detect] service error: {reply}")
        return None
    pose = reply.get(POSE_KEY)
    if pose is None or reply.get("num_grasps", 0) == 0:
        print("[detect] no grasp found")
        return None

    p = np.array(pose, dtype=float).reshape(-1)
    if p.shape != (6,):
        raise ValueError(f"expected [x, y, z, rx, ry, rz], got {p.shape[0]} values")

    T = np.eye(4)                                   # grasp relative to the TCP
    T[:3, :3] = R.from_rotvec(p[3:6]).as_matrix()
    T[:3, 3] = p[:3]

    if T_base_tcp is not None:
        T = np.asarray(T_base_tcp, dtype=float) @ T  # grasp in the base frame
    else:
        print("[detect] WARNING: no T_base_tcp given, pose is still TCP-relative")

    qx, qy, qz, qw = R.from_matrix(T[:3, :3]).as_quat()
    print(f"total {reply.get('timing_ms', {}).get('total')} ms")
    return {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3]),
            "qw": float(qw), "qx": float(qx), "qy": float(qy), "qz": float(qz)}

# def detect_part_cuboid(T_base_tcp: Optional[np.ndarray] = None) -> Optional[dict]:
#     """Bounding cuboid of the detected part, in the robot BASE frame, or None.

#     Perception returns the cuboid pose in the TCP frame; it is converted here using T_base_tcp
#     (tool pose at the moment the image was taken).

#     Returns {"x","y","z","qw","qx","qy","qz","sx","sy","sz"}  (metres, wxyz, full edge lengths).
#     """
#     reply = _client.request("bin-picking")      
#     if reply is None:
#         return None
#     obb = reply.get("obb_xyzrxryrzlwh")
#     if obb is None or len(obb) != 9:
#         print(f"[vision] bad or missing obb_xyzrxryrzlwh: {obb}")
#         return None

#     # cuboid pose in the TCP frame -> 4x4 (rx, ry, rz = rotation vector, UR convention)
#     T_tcp_obb = np.eye(4)
#     T_tcp_obb[:3, :3] = R.from_rotvec([float(v) for v in obb[3:6]]).as_matrix()
#     T_tcp_obb[:3, 3] = [float(v) for v in obb[:3]]
#     l, w, h = (float(v) for v in obb[6:9])

#     # TCP frame -> robot base frame
#     T_base_obb = np.asarray(T_base_tcp, dtype=float) @ T_tcp_obb
#     qx, qy, qz, qw = R.from_matrix(T_base_obb[:3, :3]).as_quat()   # scipy returns xyzw

#     return {
#         "x": float(T_base_obb[0, 3]), "y": float(T_base_obb[1, 3]), "z": float(T_base_obb[2, 3]),
#         "qw": float(qw), "qx": float(qx), "qy": float(qy), "qz": float(qz),
#         "sx": l, "sy": w, "sz": h,
#     }

def _cuboid_from_reply(reply: dict, T_base_tcp: Optional[np.ndarray]) -> Optional[dict]:
    """obb_xyzrxryrzlwh (TCP frame) -> base-frame cuboid dict, or None."""
    obb = reply.get("obb_xyzrxryrzlwh")
    if obb is None or len(obb) != 9:
        print(f"[vision] bad or missing obb_xyzrxryrzlwh: {obb}")
        return None

    T_tcp_obb = np.eye(4)
    T_tcp_obb[:3, :3] = R.from_rotvec([float(v) for v in obb[3:6]]).as_matrix()
    T_tcp_obb[:3, 3] = [float(v) for v in obb[:3]]
    l, w, h = (float(v) for v in obb[6:9])

    T_base_obb = np.asarray(T_base_tcp, dtype=float) @ T_tcp_obb
    qx, qy, qz, qw = R.from_matrix(T_base_obb[:3, :3]).as_quat()
    return {
        "x": float(T_base_obb[0, 3]), "y": float(T_base_obb[1, 3]), "z": float(T_base_obb[2, 3]),
        "qw": float(qw), "qx": float(qx), "qy": float(qy), "qz": float(qz),
        "sx": l, "sy": w, "sz": h,
    }


def detect_grasp_and_cuboid(T_base_tcp: Optional[np.ndarray] = None, success: bool = True, part: Optional[str] = None, service="bin-picking"):
    _client.warm_up()
    params = {"success": bool(success)}
    if part:
        params["part"] = part
    reply = _client.request(service, **params)
    if reply.get("status") != "ok":
        print(f"[detect] service error: {reply}")
        return [], None, None

    bin_pose = None
    bin_raw = reply.get(BIN_POSE_KEY)
    if bin_raw is not None:
        try:
            bin_pose = _pose6_to_dict(bin_raw, T_base_tcp)
        except Exception as e:
            print(f"[detect] bad '{BIN_POSE_KEY}': {e}")
    else:
        print(f"[detect] no '{BIN_POSE_KEY}' in reply - bin not updated")

    raw_grasps = reply.get(GRASPS_KEY)
    if not raw_grasps or reply.get("num_grasps", 0) == 0:
        print("[detect] no grasp found")
        return [], None, bin_pose

    grasps = []
    for i, g in enumerate(raw_grasps[:MAX_GRASP_CANDIDATES]):
        try:
            grasps.append(_pose6_to_dict(g, T_base_tcp))
        except Exception as e:
            print(f"[detect] bad grasp #{i + 1}: {e}")

    cuboid = _cuboid_from_reply(reply, T_base_tcp)
    print(f"[detect] {len(grasps)} grasp candidate(s), total {reply.get('timing_ms', {}).get('total')} ms")
    return grasps, cuboid, bin_pose

def _pose6_to_dict(p, T_base_tcp: Optional[np.ndarray]) -> dict:
    """[x, y, z, rx, ry, rz] (rotation vector, TCP-relative) -> {"x","y","z","qw","qx","qy","qz"}.
    If T_base_tcp is given, the pose is converted to the robot base frame."""
    p = np.array(p, dtype=float).reshape(-1)
    if p.shape != (6,):
        raise ValueError(f"expected [x, y, z, rx, ry, rz], got {p.shape[0]} values")

    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(p[3:6]).as_matrix()
    T[:3, 3] = p[:3]

    if T_base_tcp is not None:
        T = np.asarray(T_base_tcp, dtype=float) @ T
    else:
        print("[detect] WARNING: no T_base_tcp given, pose is still TCP-relative")

    qx, qy, qz, qw = R.from_matrix(T[:3, :3]).as_quat()
    return {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3]),
            "qw": float(qw), "qx": float(qx), "qy": float(qy), "qz": float(qz)}


def detect_bins(T_base_tcp: Optional[np.ndarray] = None, bin_name: Optional[str] = None) -> Optional[dict]:
    """Trigger the 'pulling bin' service and return the bin pose.
    Same conventions as detect_best_grasp: TCP-relative from the service,
    converted to the base frame when T_base_tcp (4x4) is given.
    Returns {"x","y","z","qw","qx","qy","qz"} or None."""
    # _client.warm_up()
    reply = _client.request(BIN_SERVICE, **({"part": bin_name} if bin_name else {}))
    if reply.get("status") != "ok":
        print(f"[detect_bins] service error: {reply}")
        return None
    pose = reply.get(BIN_POSE_KEY)
    if pose is None:
        print(f"[detect_bins] no '{BIN_POSE_KEY}' in reply. Keys: {list(reply.keys())}")
        return None

    result = _pose6_to_dict(pose, T_base_tcp)
    print(f"[detect_bins] total {reply.get('timing_ms', {}).get('total')} ms")
    return result

def detect_latch_point(T_base_tcp: Optional[np.ndarray] = None, require_orientation: bool = True,  bin_name: Optional[str] = None) -> Optional[dict]:
    """Ask the vision service for the bin's latching point (no warm-up needed).
    The service reports it relative to the TCP; if T_base_tcp (4x4) is given it is
    converted to the robot base frame. Returns {"x","y","z"} (a 6-value reply also
    gives "qw","qx","qy","qz"), or None."""
    reply = _client.request(LATCH_SERVICE, **({"part": bin_name} if bin_name else {}))
    if reply.get("status") != "ok":
        print(f"[latch] service error: {reply}")
        return None
    p = reply.get(LATCH_POSE_KEY)
    if p is None:
        print(f"[latch] no '{LATCH_POSE_KEY}' in reply. Keys: {list(reply.keys())}")
        return None

    p = np.array(p, dtype=float).reshape(-1)
    if p.shape == (3,):
        if require_orientation:
            print("[latch] reply has only a position, but an orientation is required")
            return None
        ...  # unchanged position-only handling
    if p.shape == (6,):
        return _pose6_to_dict(p, T_base_tcp)    # x, y, z, qw, qx, qy, qz in the base frame
    raise ValueError(f"expected 3 or 6 values for the latching point, got {p.shape[0]}")


def get_hose_cuboids(T_base_tcp: Optional[np.ndarray] = None) -> tuple:
    """Trigger the 'get_hose_cuboids' service and return (accepted, cuboids, timing_ms).

    Each cuboid's xyzrxryrz is reported relative to the TCP; when T_base_tcp (4x4) is
    provided it is converted into the robot base frame (x, y, z, qw, qx, qy, qz) along
    with dimensions sx (length), sy (width), sz (depth) and label.
    """
    reply = _client.request(HOSE_CUBOIDS_SERVICE)
    if reply.get("status") != "ok":
        print(f"[hose_cuboids] service error: {reply}")
        return False, [], {}

    accepted = bool(reply.get("accepted", False))
    timing_ms = reply.get("timing_ms") or {}
    cuboids = []
    for c in reply.get("cuboids") or []:
        try:
            pose_base = _pose6_to_dict(c["xyzrxryrz"], T_base_tcp)
            cuboids.append({
                "label": c.get("label"),
                **pose_base,
                "sx": float(c["length"]),
                "sy": float(c["width"]),
                "sz": float(c["depth"]),
                "xyzrxryrz": [float(v) for v in c["xyzrxryrz"]],
            })
        except Exception as e:
            print(f"[hose_cuboids] skipping malformed cuboid {c}: {e}")

    print(f"[hose_cuboids] accepted={accepted}, {len(cuboids)} cuboid(s), timing_ms={timing_ms}")
    return accepted, cuboids, timing_ms


if __name__ == "__main__":
    print(detect_best_grasp())