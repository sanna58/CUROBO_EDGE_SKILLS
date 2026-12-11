"""Focused tests for the UR pick-and-place and bin-pulling Behavior Trees."""
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ur_motion import Aborted
from ur_pick_place import PickPlaceController


class FakeMotion:
    """Deterministic in-memory stand-in for Motion used to verify BT control flow."""

    def __init__(self, q_init):
        self.q = np.array(q_init, dtype=float)
        self.stop = threading.Event()
        self.connected = False
        self.speed_scale = 0.25
        self.calls = []
        self.fail_on = {}  # label -> count or callable returning bool

    def _should_fail(self, label):
        rule = self.fail_on.get(label)
        if rule is None:
            return False
        if callable(rule):
            return rule()
        if rule > 0:
            self.fail_on[label] = rule - 1
            return True
        return False

    def joints(self):
        return self.q.copy()

    def tool_T(self):
        return np.eye(4)

    def check_stop(self):
        if self.stop.is_set():
            raise Aborted()

    def sleep(self, seconds):
        self.check_stop()
        self.calls.append(("sleep", seconds))

    def plan_j(self, q_goal, q_start=None, ignore=(), label="moveJ"):
        self.calls.append(("plan_j", label))
        if self._should_fail(label):
            return None
        return np.array([self.q, np.array(q_goal, dtype=float)])

    def plan_j_pose(self, T_goal, q_start=None, ignore=(), label="moveJ"):
        self.calls.append(("plan_j_pose", label))
        if self._should_fail(label):
            return None
        return np.array([self.q, self.q + 0.05])

    def plan_l(self, T_goal, q_start=None, ignore=(), label="moveL"):
        self.calls.append(("plan_l", label))
        if self._should_fail(label):
            return None
        return np.array([self.q, self.q + 0.05])

    def move_j(self, q_goal, ignore=(), label="moveJ", follow=None):
        self.check_stop()
        self.calls.append(("move_j", label))
        if self._should_fail(label):
            return False
        self.q = np.array(q_goal, dtype=float)
        return True

    def move_j_pose(self, T_goal, ignore=(), label="moveJ", follow=None):
        self.check_stop()
        self.calls.append(("move_j_pose", label))
        if self._should_fail(label):
            return False
        self.q = self.q + 0.05
        return True

    def move_l(self, T_goal, ignore=(), label="moveL", follow=None, guard=False, speed=None):
        self.check_stop()
        self.calls.append(("move_l", label))
        if self._should_fail(label):
            return False
        self.q = self.q + 0.01
        return True


def make_controller(snapshots=None):
    ctrl = PickPlaceController(
        HERE / "cell_config.yaml",
        on_tree_change=(snapshots.append if snapshots is not None else None),
    )
    ctrl.use_vision = False
    ctrl.cfg["vision"]["settle_s"] = 0.0
    ctrl.motion = FakeMotion(np.radians(ctrl.cfg["home_default"][:6]))
    return ctrl


def test_go_home_lift_and_retry():
    snapshots = []
    ctrl = make_controller(snapshots)
    ctrl.motion.q = np.zeros(6)
    ctrl.motion.fail_on["moveJ home (default)"] = 1  # fail first moveJ, succeed after lift

    assert ctrl.go_home(settle=True) is True
    labels = [c[1] for c in ctrl.motion.calls]
    assert "lift 0.25 m" in labels
    assert labels.count("moveJ home (default)") == 2
    assert any("LiftAndRetryHome" in s for s in snapshots)


def test_pull_bins_success_and_tree_snapshots():
    snapshots = []
    ctrl = make_controller(snapshots)
    ctrl.place_order({"part_a": 1, "part_b": 1})

    ok = ctrl.pull_bins(["part_a", "part_b"])
    assert ok is True
    assert ctrl.pulled == {"part_a_box", "part_b_box"}
    assert ctrl.home_override["pulled_ok"] is True
    assert any("PullBinsOrder" in s and "[✓]" in s for s in snapshots)


def test_pull_bin_latched_recovery_rotates_wrist3_and_homes():
    ctrl = make_controller()
    ctrl.place_order({"part_a": 1})
    ctrl.motion.fail_on["pull the bin"] = 1  # fail AFTER HookEdge set bb.latched = True

    ok = ctrl.pull_bins(["part_a"])
    assert ok is False
    assert "part_a_box" not in ctrl.pulled
    assert ctrl.home_override["pulled_ok"] is False

    labels = [c[1] for c in ctrl.motion.calls]
    assert any(isinstance(lbl, str) and lbl.startswith("wrist_3 to ") for lbl in labels)
    assert labels[-1] == 0.0  # GoHomeRecovery settled


def test_pull_bin_aborted_skips_recovery():
    ctrl = make_controller()
    ctrl.place_order({"part_a": 1})

    def trigger_estop():
        ctrl.motion.stop.set()
        raise Aborted()

    ctrl.motion.fail_on["pull the bin"] = trigger_estop
    with pytest.raises(Aborted):
        ctrl.pull_bin("part_a")

    labels = [c[1] for c in ctrl.motion.calls]
    assert not any(isinstance(lbl, str) and lbl.startswith("wrist_3 to ") for lbl in labels)


def test_pick_order_success_and_drop_back_retry():
    snapshots = []
    ctrl = make_controller(snapshots)
    ctrl.place_order({"part_a": 2})
    # Force first drop_zone move to fail -> triggers DropBackAbovePick -> grasp_failed -> retries and succeeds!
    ctrl.motion.fail_on["moveJ to drop zone"] = 1

    ok = ctrl.run_order(hose=False)
    assert ok is True
    assert ctrl.remaining["part_a"] == 0
    labels = [c[1] for c in ctrl.motion.calls]
    assert "above pick pose" in labels
    assert any("PickPlaceOrder" in s for s in snapshots)


def test_pick_order_detection_exhausted_skips_operation():
    ctrl = make_controller()
    ctrl.place_order({"part_a": 1})
    ctrl.detect = MagicMock(return_value=[])

    ok = ctrl.run_order(hose=False)
    assert ok is True
    assert ctrl.detect.call_count == ctrl.cfg["vision"]["retries"]
    assert ctrl.processed == {1}
    assert ctrl.remaining["part_a"] == 1


def test_pick_order_place_failed_stops_immediately():
    ctrl = make_controller()
    ctrl.place_order({"part_a": 2})
    ctrl.motion.fail_on["retract along tool"] = 1

    ok = ctrl.run_order(hose=False)
    assert ok is False
    assert ctrl.remaining["part_a"] == 2
    assert 1 not in ctrl.processed


def test_hose_pick_order_runs_wrist_turn_and_verification():
    ctrl = make_controller()
    ctrl.place_order({"part_d": 1})

    ok = ctrl.run_order(hose=True)
    assert ok is True
    assert ctrl.remaining["part_d"] == 0
    labels = [c[1] for c in ctrl.motion.calls]
    assert any(isinstance(lbl, str) and lbl.startswith("wrist_3 to 100") for lbl in labels)
