"""Behavior tree builders and runner for UR bin pulling and pick-and-place operations."""
import math

import py_trees
from py_trees import decorators
from py_trees.common import Status
from py_trees.composites import Selector, Sequence

from ur_bt_behaviors import (
    AllBinsPulled,
    ApproachGrasp,
    CheckHolding,
    DetectBinAndLatch,
    DetectGrasps,
    DropBackAbovePick,
    HandlePickOutcome,
    HookEdge,
    InitOrder,
    IsAtHome,
    IsHoseMode,
    IsLatched,
    IsOrderDone,
    Lift,
    LogMessage,
    MarkBinPulled,
    MarkBinsPulledOk,
    MarkOperationSkipped,
    MoveJHome,
    MovePreHover,
    MoveToBinViewPose,
    MoveToDropZone,
    PullBinSweep,
    RepeatUntil,
    ReportOrderResult,
    ResetHomeOverride,
    RetractAndLift,
    RetractFromBin,
    RotateWrist3ToUnhook,
    RunInUnderEdge,
    SelectNextBin,
    SelectNextOperation,
    SetGripper,
    Settle,
    TurnWrist3,
    UnhookFromBin,
    VerifyHoseGrasp,
)


def build_go_home_tree(ctrl, target_key=None, fixed_name=None, settle=True, name="GoHome"):
    """Move to the target home joint configuration, with a straight-lift retry if blocked."""
    move_to_home = Selector(
        name="MoveToHome",
        memory=True,
        children=[
            MoveJHome(ctrl, target_key=target_key, fixed_name=fixed_name),
            Sequence(
                name="LiftAndRetryHome",
                memory=True,
                children=[
                    LogMessage("LogLiftRetry", ctrl, "[home] trying a straight lift before retrying"),
                    Lift(ctrl, lambda: ctrl.cfg["motion"]["retreat_height"], name="RetreatLift"),
                    MoveJHome(ctrl, target_key=target_key, fixed_name=fixed_name, name="RetryMoveJHome"),
                ],
            ),
        ],
    )
    move_children = [move_to_home]
    if settle:
        move_children.append(
            Settle(ctrl, lambda: ctrl.cfg["vision"]["settle_s"], name="HomeSettle")
        )
    return Selector(
        name=name,
        memory=True,
        children=[
            IsAtHome(ctrl, target_key=target_key, fixed_name=fixed_name),
            Sequence(name="MoveHomeAndSettle", memory=True, children=move_children),
        ],
    )


def build_pull_bin_tree(ctrl, name="PullBin"):
    """Pull a single bin (read from bb.current_part) with latched-wrist + go-home recovery.

    Exceptions (Aborted / RobotFault) propagate out of tick() without triggering recovery.
    """
    pull_seq = Sequence(
        name="PullBinSequence",
        memory=True,
        children=[
            build_go_home_tree(ctrl, settle=True, name="GoHomeBeforePull"),
            DetectBinAndLatch(ctrl),
            MovePreHover(ctrl),
            RunInUnderEdge(ctrl),
            HookEdge(ctrl),
            PullBinSweep(ctrl),
            UnhookFromBin(ctrl),
            RetractFromBin(ctrl),
            MoveToBinViewPose(ctrl),
        ],
    )

    unhook_if_latched = decorators.FailureIsSuccess(
        name="TryUnhookIfLatched",
        child=Selector(
            name="UnhookIfLatched",
            memory=True,
            children=[
                decorators.Inverter(name="NotLatched", child=IsLatched(ctrl)),
                RotateWrist3ToUnhook(ctrl),
            ],
        ),
    )

    recover_home = decorators.FailureIsSuccess(
        name="TryRecoverHome",
        child=Selector(
            name="RecoverHome",
            memory=True,
            children=[
                build_go_home_tree(ctrl, settle=True, name="GoHomeRecovery"),
                LogMessage("LogRecoverHomeFailed", ctrl, "Could not reach home"),
            ],
        ),
    )

    recovery = Sequence(
        name="PullBinRecovery",
        memory=True,
        children=[
            unhook_if_latched,
            recover_home,
            py_trees.behaviours.Failure(name="PullBinFailed"),
        ],
    )

    return Selector(name=name, memory=True, children=[pull_seq, recovery])


def build_pull_bins_tree(ctrl, names):
    """Pull all unpulled bins in `names`, stopping on the first failure."""
    names = list(names)

    pull_one_bin = Sequence(
        name="PullOneBin",
        memory=True,
        children=[
            SelectNextBin(ctrl),
            Selector(
                name="PullBinOrStop",
                memory=True,
                children=[
                    build_pull_bin_tree(ctrl),
                    LogMessage(
                        "LogPullStopped",
                        ctrl,
                        lambda bb: f"Stopping: {bb.current_part}_box was not pulled",
                        return_status=Status.FAILURE,
                        reads=("current_part",),
                    ),
                ],
            ),
            MarkBinPulled(ctrl),
        ],
    )

    bin_loop_step = Selector(
        name="BinLoopStep",
        memory=True,
        children=[
            AllBinsPulled(ctrl),
            pull_one_bin,
        ],
    )

    bb_check = py_trees.blackboard.Client(name="PullBinsDoneCheck", namespace=ctrl.bb_namespace)
    bb_check.register_key(key="bin_queue", access=py_trees.common.Access.READ)

    def all_pulled():
        if not bb_check.exists("bin_queue"):
            return True
        return all(f"{p}_box" in ctrl.pulled for p in bb_check.bin_queue)

    return Sequence(
        name="PullBinsOrder",
        memory=True,
        children=[
            ResetHomeOverride(ctrl, names),
            Selector(
                name="InitialGoHome",
                memory=True,
                children=[
                    build_go_home_tree(ctrl, settle=True, name="GoHomeStart"),
                    LogMessage("LogStartHomeFailed", ctrl, "Could not reach home", return_status=Status.FAILURE),
                ],
            ),
            RepeatUntil(name="PullAllBins", child=bin_loop_step, done_fn=all_pulled),
            MarkBinsPulledOk(ctrl),
        ],
    )


def build_pick_and_place_tree(ctrl):
    """Execute one pick-and-place cycle for the current blackboard operation."""
    hose_check = Selector(
        name="HoseVerification",
        memory=True,
        children=[
            decorators.Inverter(name="NotHoseMode", child=IsHoseMode(ctrl)),
            Sequence(
                name="VerifyHose",
                memory=True,
                children=[
                    TurnWrist3(
                        ctrl,
                        lambda: math.radians(ctrl.cfg["hose"]["wrist3_deg"]),
                        name="TurnWrist3ForHose",
                    ),
                    Settle(ctrl, lambda: ctrl.cfg["vision"]["settle_s"], name="HoseSettle"),
                    VerifyHoseGrasp(ctrl),
                ],
            ),
        ],
    )

    place_part = Selector(
        name="PlacePart",
        memory=True,
        children=[
            Sequence(
                name="PlaceAtDropZone",
                memory=True,
                children=[
                    MoveToDropZone(ctrl),
                    SetGripper(ctrl, closed=False, set_pick_status="done", name="ReleaseAtDropZone"),
                ],
            ),
            DropBackAbovePick(ctrl),
        ],
    )

    return Sequence(
        name="PickAndPlace",
        memory=True,
        children=[
            ApproachGrasp(ctrl),
            SetGripper(ctrl, closed=True, set_pick_status="place_failed", name="CloseGripper"),
            RetractAndLift(ctrl),
            build_go_home_tree(ctrl, target_key="home_target", settle=False, name="GoHomeAfterPick"),
            CheckHolding(ctrl),
            hose_check,
            place_part,
        ],
    )


def build_pick_order_tree(ctrl, hose=False):
    """Run the complete pick-and-place order (standard or hose picking)."""
    retries = max(1, int(ctrl.cfg["vision"]["retries"]))
    detect_with_retries = decorators.Retry(
        name="RetryDetectGrasps",
        child=DetectGrasps(ctrl),
        num_failures=retries,
    )

    process_one_op = Sequence(
        name="ProcessOperation",
        memory=True,
        children=[
            SelectNextOperation(ctrl),
            Selector(
                name="GoHomeForOpOrStop",
                memory=True,
                children=[
                    build_go_home_tree(ctrl, target_key="home_target", settle=True, name="GoHomeForOp"),
                    LogMessage(
                        "LogHomeStop",
                        ctrl,
                        "Could not reach home - stopping",
                        return_status=Status.FAILURE,
                    ),
                ],
            ),
            Selector(
                name="DetectAndExecute",
                memory=True,
                children=[
                    Sequence(
                        name="SkipIfNoGrasps",
                        memory=True,
                        children=[
                            decorators.Inverter(name="DetectionFailed", child=detect_with_retries),
                            MarkOperationSkipped(ctrl),
                        ],
                    ),
                    Sequence(
                        name="ExecutePickAndPlace",
                        memory=True,
                        children=[
                            decorators.FailureIsSuccess(
                                name="CapturePickOutcome",
                                child=build_pick_and_place_tree(ctrl),
                            ),
                            HandlePickOutcome(ctrl),
                        ],
                    ),
                ],
            ),
        ],
    )

    order_loop_step = Selector(
        name="OrderLoopStep",
        memory=True,
        children=[
            IsOrderDone(ctrl),
            process_one_op,
        ],
    )

    def order_done():
        if not any(v > 0 for v in ctrl.remaining.values()):
            return True
        return not any(o["object_id"] not in ctrl.processed for o in ctrl.operations)

    final_go_home = decorators.FailureIsSuccess(
        name="TryFinalGoHome",
        child=Selector(
            name="FinalGoHome",
            memory=True,
            children=[
                build_go_home_tree(ctrl, target_key="last_name", settle=True, name="GoHomeFinal"),
                LogMessage("LogFinalHomeFailed", ctrl, "Could not reach home"),
            ],
        ),
    )

    return Sequence(
        name="HosePickOrder" if hose else "PickPlaceOrder",
        memory=True,
        children=[
            InitOrder(ctrl, hose=hose),
            RepeatUntil(name="ProcessAllOperations", child=order_loop_step, done_fn=order_done),
            ReportOrderResult(ctrl),
            final_go_home,
        ],
    )


from bt_common import run_behavior_tree


def run_tree(ctrl, root):
    """Execute a py_trees Behavior Tree to completion (SUCCESS or FAILURE)."""
    return run_behavior_tree(ctrl, root, check_stop=ctrl.motion.check_stop)
