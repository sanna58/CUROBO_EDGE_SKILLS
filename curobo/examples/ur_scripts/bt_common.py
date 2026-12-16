"""Shared py_trees Behavior Tree primitives and Viser live-tree panel."""
import html
import threading
import time

import py_trees
from py_trees.common import Access, Status


class OperationTimer:
    """Tracks planning and execution time per motion segment, operation, and full run."""

    def __init__(self, log=print):
        self._log = log
        self._run_label = None
        self._run_t0 = None
        self._step = None
        self._op = None
        self._completed_ops = []
        self._orphan_segments = []

    def start_run(self, label):
        self._run_label = label
        self._run_t0 = time.perf_counter()
        self._step = None
        self._op = None
        self._completed_ops = []
        self._orphan_segments = []

    def set_step(self, step_name):
        self._step = step_name

    def start_operation(self, label):
        if self._op is not None:
            self.finish_operation("interrupted")
        self._op = {
            "label": label,
            "t0": time.perf_counter(),
            "segments": [],
        }

    def record(self, segment, planner_name, plan_s, exec_s=0.0, ok=True):
        entry = {
            "step": self._step or segment,
            "segment": segment,
            "planner": planner_name,
            "plan_s": float(plan_s),
            "exec_s": float(exec_s),
            "ok": bool(ok),
        }
        if self._op is not None:
            self._op["segments"].append(entry)
        else:
            self._orphan_segments.append(entry)
        tag = "OK" if ok else "FAIL"
        self._log(
            f"[timing] {entry['step']} | {segment} [{planner_name}]: "
            f"plan={plan_s:.3f}s, exec={exec_s:.3f}s [{tag}]"
        )

    @staticmethod
    def _aggregate_by_planner(segments):
        by_planner = {}
        for s in segments:
            p = by_planner.setdefault(s["planner"], {"plan_s": 0.0, "exec_s": 0.0, "calls": 0})
            p["plan_s"] += s["plan_s"]
            p["exec_s"] += s["exec_s"]
            p["calls"] += 1
        return by_planner

    def finish_operation(self, status=None):
        if self._op is None:
            return None
        op = self._op
        self._op = None
        wall_s = time.perf_counter() - op["t0"]
        segs = op["segments"]
        plan_total = sum(s["plan_s"] for s in segs)
        exec_total = sum(s["exec_s"] for s in segs)
        summary = {
            "label": op["label"],
            "status": status or "done",
            "plan_s": plan_total,
            "exec_s": exec_total,
            "wall_s": wall_s,
            "segments": segs,
        }
        self._completed_ops.append(summary)

        header = f"TIMING BREAKDOWN: {summary['label']} ({summary['status']})"
        lines = [
            f"================ {header} ================",
            f"Total planning time : {plan_total:.3f}s ({len(segs)} segment(s))",
            f"Total execution time: {exec_total:.3f}s",
            f"Total operation wall: {wall_s:.3f}s",
        ]
        if segs:
            lines.append("--- By motion segment ---")
            for idx, s in enumerate(segs, 1):
                pct = (100.0 * s["plan_s"] / plan_total) if plan_total > 0 else 0.0
                tag = "OK" if s["ok"] else "FAIL"
                lines.append(
                    f"  {idx}. {s['step']} | {s['segment']} [{s['planner']}] "
                    f"plan={s['plan_s']:.3f}s ({pct:.1f}%) | exec={s['exec_s']:.3f}s [{tag}]"
                )
            lines.append("--- By planner ---")
            for pname, stats in self._aggregate_by_planner(segs).items():
                pct = (100.0 * stats["plan_s"] / plan_total) if plan_total > 0 else 0.0
                lines.append(
                    f"  {pname}: plan={stats['plan_s']:.3f}s ({pct:.1f}%) | "
                    f"exec={stats['exec_s']:.3f}s ({stats['calls']} call(s))"
                )
        lines.append("=" * (len(header) + 34))
        self._log("\n".join(lines))
        return summary

    def finish_run(self):
        if self._op is not None:
            self.finish_operation("stopped")
        if self._run_label is None:
            return None
        wall_s = time.perf_counter() - self._run_t0
        all_segs = [s for op in self._completed_ops for s in op["segments"]] + list(self._orphan_segments)
        plan_total = sum(s["plan_s"] for s in all_segs)
        exec_total = sum(s["exec_s"] for s in all_segs)

        header = f"RUN TIMING SUMMARY: {self._run_label}"
        lines = [
            f"================ {header} ================",
            f"Operations          : {len(self._completed_ops)}",
            f"Total planning time : {plan_total:.3f}s ({len(all_segs)} segment(s))",
            f"Total execution time: {exec_total:.3f}s",
            f"Total run wall time : {wall_s:.3f}s",
        ]
        if self._completed_ops:
            lines.append("--- By operation ---")
            for idx, op in enumerate(self._completed_ops, 1):
                pct = (100.0 * op["plan_s"] / plan_total) if plan_total > 0 else 0.0
                lines.append(
                    f"  {idx}. {op['label']} ({op['status']}): "
                    f"plan={op['plan_s']:.3f}s ({pct:.1f}%) | exec={op['exec_s']:.3f}s | wall={op['wall_s']:.3f}s"
                )
        if self._orphan_segments:
            orp_plan = sum(s["plan_s"] for s in self._orphan_segments)
            orp_exec = sum(s["exec_s"] for s in self._orphan_segments)
            pct = (100.0 * orp_plan / plan_total) if plan_total > 0 else 0.0
            lines.append(
                f"  (other/final moves): plan={orp_plan:.3f}s ({pct:.1f}%) | exec={orp_exec:.3f}s"
            )
        if all_segs:
            lines.append("--- By planner ---")
            for pname, stats in self._aggregate_by_planner(all_segs).items():
                pct = (100.0 * stats["plan_s"] / plan_total) if plan_total > 0 else 0.0
                lines.append(
                    f"  {pname}: plan={stats['plan_s']:.3f}s ({pct:.1f}%) | "
                    f"exec={stats['exec_s']:.3f}s ({stats['calls']} call(s))"
                )
        lines.append("=" * (len(header) + 34))
        self._log("\n".join(lines))
        result = {
            "label": self._run_label,
            "plan_s": plan_total,
            "exec_s": exec_total,
            "wall_s": wall_s,
            "operations": list(self._completed_ops),
        }
        self._run_label = None
        return result


class RepeatUntil(py_trees.decorators.Decorator):
    """Repeat child across ticks until `done_fn()` returns True or child returns FAILURE."""

    def __init__(self, name, child, done_fn):
        super().__init__(name=name, child=child)
        self._done_fn = done_fn

    def update(self):
        if self.decorated.status == Status.RUNNING:
            return Status.RUNNING
        if self.decorated.status == Status.FAILURE:
            return Status.FAILURE
        return Status.SUCCESS if self._done_fn() else Status.RUNNING


class ContextBehaviour(py_trees.behaviour.Behaviour):
    """Base leaf behavior with scoped Blackboard access and live GUI status updates."""

    def __init__(self, name, ctx, reads=(), writes=()):
        super().__init__(name=name)
        self.ctx = ctx
        self.bb = self.attach_blackboard_client(name=name, namespace=ctx.bb_namespace)
        for key in reads:
            self.bb.register_key(key=key, access=Access.READ)
        for key in writes:
            self.bb.register_key(key=key, access=Access.WRITE)

    def update(self):
        self.status = Status.RUNNING
        timer = getattr(self.ctx, "timer", None)
        if timer is not None:
            timer.set_step(self.name)
        self.ctx.notify_tree()
        return self._execute()

    def _execute(self):
        raise NotImplementedError


class LogMessage(ContextBehaviour):
    """Print a diagnostic message and return a fixed status."""

    def __init__(self, name, ctx, message, return_status=Status.SUCCESS, reads=()):
        super().__init__(name, ctx, reads=reads)
        self._message = message
        self._return_status = return_status

    def _execute(self):
        msg = self._message(self.bb) if callable(self._message) else self._message
        print(msg)
        self.feedback_message = msg
        return self._return_status


def run_behavior_tree(ctx, root, check_stop=None):
    """Setup and tick a py_trees BehaviorTree to completion, pushing live snapshots."""
    tree = py_trees.trees.BehaviourTree(root)
    ctx.active_tree = tree
    tree.setup()
    ctx.notify_tree()
    try:
        while True:
            if check_stop is not None:
                check_stop()
            tree.tick(post_tick_handler=lambda _: ctx.notify_tree())
            if root.status != Status.RUNNING:
                return root.status
    finally:
        ctx.notify_tree()


class GuiTreeView:
    """Live color-coded Behavior Tree status panel in Viser."""

    _STATUS_COLORS = (
        ("[✓]", "#22c55e"),
        ("[*]", "#f59e0b"),
        ("[✕]", "#ef4444"),
        ("[-]", "#9ca3af"),
    )

    def __init__(self, server, height_px=260):
        self._height = height_px
        self._lock = threading.RLock()
        self._last = ""
        with server.gui.add_folder("Behavior Tree"):
            self._html = server.gui.add_html(self._wrap("(idle)"))

    def _wrap(self, body):
        return (
            f'<div style="height:{self._height}px; overflow:auto; font-family:monospace; '
            'font-size:11px; white-space:pre; padding:6px; '
            f'border:1px solid #8886; border-radius:4px;">{body}</div>'
        )

    def _colorize(self, text):
        escaped = html.escape(text)
        for token, color in self._STATUS_COLORS:
            escaped = escaped.replace(
                html.escape(token),
                f'<span style="color:{color}; font-weight:bold;">{html.escape(token)}</span>',
            )
        return escaped

    def update(self, text):
        with self._lock:
            if text == self._last:
                return
            self._last = text
            self._html.content = self._wrap(self._colorize(text or "(idle)"))
