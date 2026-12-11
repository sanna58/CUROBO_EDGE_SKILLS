"""Shared py_trees Behavior Tree primitives and Viser live-tree panel."""
import html
import threading

import py_trees
from py_trees.common import Access, Status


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
