"""Viser GUI and 3D robot viewer for ur_pick_place.py.

    python ur_pick_place_gui.py --config cell_config.yaml

Needs next to it: ur_pick_place.py, ur_motion.py, ur_bt_behaviors.py, ur_bt_trees.py,
                  vision_client.py, robotiq_gripper.py
"""
import argparse
import collections
import html
import sys
import threading
import time
from pathlib import Path

import numpy as np
import viser
from viser.extras import ViserUrdf

from bt_common import GuiTreeView
from ur_motion import UR_JOINT_ORDER
from ur_pick_place import PickPlaceController

FINGERS = {"robotiq_hande_left_finger_joint": 0.0125, "robotiq_hande_right_finger_joint": 0.0125}


class GuiLog:
    def __init__(self, server, max_lines=300, height_px=120):
        self._lines = collections.deque(maxlen=max_lines)
        self._partial, self._height = "", height_px
        self._lock = threading.RLock()
        self._busy = False
        with server.gui.add_folder("Log"):
            self._html = server.gui.add_html(self._wrap("(no messages yet)"))
            server.gui.add_button("Clear log").on_click(lambda _: self.clear())

    def _wrap(self, body):
        return (f'<div style="height:{self._height}px; overflow-y:auto; font-family:monospace; '
                'font-size:11px; white-space:pre-wrap; word-break:break-word; padding:6px; '
                f'border:1px solid #8886; border-radius:4px;">{body}</div>')

    def _render(self):
        body = html.escape("\n".join(reversed(self._lines))) or "(no messages yet)"
        self._html.content = self._wrap(body)

    def add(self, text):
        with self._lock:
            if self._busy:
                return
            self._busy = True
            try:
                self._partial += text
                *done, self._partial = self._partial.split("\n")
                done = [l for l in done if l.strip()]
                if done:
                    stamp = time.strftime("%H:%M:%S")
                    self._lines.extend(f"{stamp}  {l}" for l in done)
                    self._render()
            finally:
                self._busy = False

    def clear(self):
        with self._lock:
            self._lines.clear()
            self._render()


class _Tee:
    def __init__(self, log, mirror):
        self._log, self._mirror = log, mirror

    def write(self, text):
        self._mirror.write(text)
        self._log.add(text)
        return len(text)

    def flush(self):
        self._mirror.flush()

    def __getattr__(self, name):
        return getattr(self._mirror, name)


class App:
    def __init__(self, config_path, port):
        self._path_handle = None
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.ctrl = PickPlaceController(
            config_path,
            on_state=self.show_robot,
            on_path=self.show_path,
            on_order_change=self.render_order,
            on_tree_change=self.show_tree,
        )
        self.robot_view = ViserUrdf(self.server, urdf_or_path=Path(self.ctrl.urdf), root_node_name="/robot")
        self.view_joints = list(self.robot_view.get_actuated_joint_limits().keys())
        self.show_robot(self.ctrl.motion.q)
        self._build_gui()

    # ===================================================================== viewer
    def show_robot(self, q):
        values = dict(zip(UR_JOINT_ORDER, q))
        values.update(FINGERS)
        self.robot_view.update_cfg(np.array([values.get(n, 0.0) for n in self.view_joints]))

    def show_path(self, points):
        if self._path_handle is not None:
            self._path_handle.remove()
            self._path_handle = None
        if np.ptp(np.array(points), axis=0).max() > 1e-3:
            self._path_handle = self.server.scene.add_spline_catmull_rom(
                "/planned_path", np.array(points), color=(0, 200, 0), line_width=3.0)

    def show_tree(self, text):
        if hasattr(self, "tree_view"):
            self.tree_view.update(text)

    # ===================================================================== GUI callbacks
    def render_order(self):
        if not hasattr(self, "order_status"):
            return
        if not self.ctrl.ordered:
            self.order_status.content = "**No active order**"
            return
        lines = ["| Part | Ordered | Done | Remaining |", "|---|---|---|---|"]
        lines += [
            f"| {p} | {n} | {n - self.ctrl.remaining[p]} | {self.ctrl.remaining[p]} |"
            for p, n in self.ctrl.ordered.items()
        ]
        left = sum(self.ctrl.remaining.values())
        lines += ["", "**Order complete**" if left == 0 else f"**{left} part(s) remaining**"]
        self.order_status.content = "\n".join(lines)

    def on_place_order(self, _=None):
        if self.ctrl.place_order({p: w.value for p, w in self.order_inputs.items()}):
            for w in self.order_inputs.values():
                w.value = 0

    def on_toggle_robot(self, _=None):
        if self.robot_toggle.value:
            if not self.ctrl.connect_robot():
                self.robot_toggle.value = False
        else:
            if not self.ctrl.disconnect_robot():
                self.robot_toggle.value = True

    def on_refresh(self, _=None):
        if self._path_handle is not None:
            self._path_handle.remove()
            self._path_handle = None
        self.ctrl.refresh()

    # ===================================================================== layout
    def _build_gui(self):
        gui = self.server.gui
        gui.add_button("EMERGENCY STOP", color="red").on_click(lambda _: self.ctrl.estop())
        gui.add_button("Release E-Stop", color="yellow").on_click(lambda _: self.ctrl.release())
        part_names = sorted(n for n, a in self.ctrl.cfg["assets"].items() if a.get("role") == "part")
        with gui.add_folder("Order"):
            self.order_inputs = {p: gui.add_number(p, initial_value=0, min=0, max=20, step=1)
                                 for p in part_names}
            gui.add_button("Place order", color="green").on_click(self.on_place_order)
            gui.add_button("Clear order").on_click(lambda _: self.ctrl.clear_order())
            self.order_status = gui.add_markdown("**No active order**")
        self.robot_toggle = gui.add_checkbox("Connect to Real Robot", initial_value=False)
        self.robot_toggle.on_update(self.on_toggle_robot)
        vision_cb = gui.add_checkbox("Vision Client", initial_value=self.ctrl.use_vision)
        vision_cb.on_update(lambda _: setattr(self.ctrl, "use_vision", vision_cb.value))
        speed = gui.add_slider("Speed scale", min=0.05, max=1.0, step=0.05,
                               initial_value=float(self.ctrl.cfg["motion"]["speed_scale"]))
        speed.on_update(lambda _: setattr(self.ctrl.motion, "speed_scale", speed.value))
        gui.add_button("Pull Bin", color="green").on_click(lambda _: self.ctrl.on_pull())
        gui.add_button("Grasp", color="blue").on_click(lambda _: self.ctrl.on_pick(False))
        gui.add_button("Hose Picking", color="violet").on_click(lambda _: self.ctrl.on_pick(True))
        gui.add_button("Refresh", color="orange").on_click(self.on_refresh)
        self.tree_view = GuiTreeView(self.server)
        self.log = GuiLog(self.server)


def main():
    parser = argparse.ArgumentParser(description="UR pick and place GUI (Viser)")
    parser.add_argument("--config", default=str(Path(__file__).with_name("cell_config.yaml")))
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    app = App(args.config, args.port)
    sys.stdout, sys.stderr = _Tee(app.log, sys.__stdout__), _Tee(app.log, sys.__stderr__)
    print(f"Running at http://localhost:{args.port}  (Ctrl+C to exit)")
    try:
        while True:
            if app.ctrl.motion.connected and not app.ctrl.busy.locked():
                try:
                    app.show_robot(app.ctrl.motion.joints())
                except Exception:
                    pass        # disconnected between the check and the read
            time.sleep(0.1)
    except KeyboardInterrupt:
        app.ctrl.motion.stop.set()
    finally:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


if __name__ == "__main__":
    main()
