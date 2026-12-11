"""Behavior tree builders and runner for pick_place_panda.py (cuRobo + UR + WARA DB)."""
import py_trees
from py_trees import decorators
from py_trees.common import Access, Status
from py_trees.composites import Selector, Sequence

from panda_bt_behaviors import (
    AllBinsPulled,
    ApproachGraspCandidate,
    AttachAndPullBin,
    AttachPartSpheres,
    CheckStillMovingBeforePlace,
    CloseGripperAndComputeRel,
    DetectAndAddBin,
    DetectLatchAndComputeSweep,
    DetectPartAndBin,
    DropBackInBin,
    FinalUpdateAndGoHome,
    HandlePickOutcome,
    HasDetectedGraspsAndCuboid,
    HookBinEdge,
    InitPickOrder,
    IsHoseMode,
    IsPickOrderDone,
    LiftToHomeWithPart,
    LogMessage,
    MarkBinPulled,
    MarkBinsPulledOk,
    MarkOperationSkipped,
    MovePreHover,
    MoveToBinViewPose,
    MoveToDropZone,
    MoveToHome,
    RecoverFromFailedBinPull,
    ReleaseAtDropZone,
    RepeatUntil,
    ReportPickOrderResult,
    ResetPullHomeOverride,
    RotateAndRetractFromBin,
    RunInUnderEdge,
    SelectNextBin,
    SelectNextOperation,
    SetWrist3ForHose,
    SnapBinToDetectedPose,
    UnhookFromBin,
    VerifyAndReplaceHoseCuboids,
    VerifyGripperHolding,
)


def build_panda_pull_bin_tree(ctx, name="PullBin"):
    """Pull a single bin (bb.current_part / bb.current_box) with latched-wrist recovery."""
    pull_seq = Sequence(
        name="PullBinSequence",
        memory=True,
        children=[
            Selector(
                name="GoHomeBeforePullOrLog",
                memory=True,
                children=[
                    MoveToHome(ctx, use_bin_pull_planner=True, name="GoHomeBeforePull"),
                    LogMessage(
                        "LogHomeBeforePullFailed",
                        ctx,
                        "Could not reach home - stopping",
                        return_status=Status.FAILURE,
                    ),
                ],
            ),
            DetectAndAddBin(ctx),
            DetectLatchAndComputeSweep(ctx),
            MovePreHover(ctx),
            RunInUnderEdge(ctx),
            HookBinEdge(ctx),
            AttachAndPullBin(ctx),
            UnhookFromBin(ctx),
            RotateAndRetractFromBin(ctx),
            MoveToBinViewPose(ctx),
        ],
    )

    return Selector(
        name=name,
        memory=True,
        children=[
            pull_seq,
            RecoverFromFailedBinPull(ctx),
        ],
    )


def build_panda_pull_bins_tree(ctx, part_names_needed):
    """Pull all unpulled bins in `part_names_needed`, stopping on the first failure."""
    part_names_needed = list(part_names_needed)

    pull_one_bin = Sequence(
        name="PullOneBin",
        memory=True,
        children=[
            SelectNextBin(ctx),
            Selector(
                name="PullBinOrStop",
                memory=True,
                children=[
                    build_panda_pull_bin_tree(ctx),
                    LogMessage(
                        "LogPullStopped",
                        ctx,
                        lambda bb: f"Stopping: {bb.current_box} was not pulled",
                        return_status=Status.FAILURE,
                        reads=("current_box",),
                    ),
                ],
            ),
            MarkBinPulled(ctx),
        ],
    )

    bin_loop_step = Selector(
        name="BinLoopStep",
        memory=True,
        children=[
            AllBinsPulled(ctx),
            pull_one_bin,
        ],
    )

    bb_check = py_trees.blackboard.Client(name="PandaPullBinsCheck", namespace=ctx.bb_namespace)
    bb_check.register_key(key="bin_queue", access=Access.READ)

    def all_pulled():
        if not bb_check.exists("bin_queue"):
            return True
        return all(ctx.box_for(p) in ctx.pulled_boxes for p in bb_check.bin_queue)

    return Sequence(
        name="PullBinsOrder",
        memory=True,
        children=[
            ResetPullHomeOverride(ctx, part_names_needed),
            Selector(
                name="InitialGoHome",
                memory=True,
                children=[
                    MoveToHome(ctx, use_bin_pull_planner=True, name="GoHomeStart"),
                    LogMessage(
                        "LogStartHomeFailed",
                        ctx,
                        "Could not reach home",
                        return_status=Status.FAILURE,
                    ),
                ],
            ),
            RepeatUntil(name="PullAllBins", child=bin_loop_step, done_fn=all_pulled),
            MarkBinsPulledOk(ctx),
        ],
    )


def build_panda_pick_and_place_tree(ctx):
    """Execute one pick-and-place cycle (standard or hose) for the current operation."""
    hose_verification = Selector(
        name="HoseVerification",
        memory=True,
        children=[
            decorators.Inverter(name="NotHoseMode", child=IsHoseMode(ctx)),
            Sequence(
                name="VerifyHose",
                memory=True,
                children=[
                    SetWrist3ForHose(ctx),
                    VerifyAndReplaceHoseCuboids(ctx),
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
                    MoveToDropZone(ctx),
                    ReleaseAtDropZone(ctx),
                ],
            ),
            DropBackInBin(ctx),
        ],
    )

    return Sequence(
        name="PickAndPlace",
        memory=True,
        children=[
            ApproachGraspCandidate(ctx),
            CloseGripperAndComputeRel(ctx),
            LiftToHomeWithPart(ctx),
            VerifyGripperHolding(ctx),
            hose_verification,
            CheckStillMovingBeforePlace(ctx),
            AttachPartSpheres(ctx),
            place_part,
        ],
    )


def build_panda_pick_order_tree(ctx, hose=False):
    """Run the complete pick-and-place or hose-picking order."""
    retries = max(1, int(ctx.DETECT_RETRIES))
    detect_with_retries = decorators.FailureIsSuccess(
        name="TryDetectWithRetries",
        child=decorators.Retry(
            name="RetryDetectPartAndBin",
            child=DetectPartAndBin(ctx),
            num_failures=retries,
        ),
    )

    process_one_op = Sequence(
        name="ProcessOperation",
        memory=True,
        children=[
            SelectNextOperation(ctx),
            Selector(
                name="GoHomeForOpOrStop",
                memory=True,
                children=[
                    MoveToHome(ctx, target_key="home_target", name="GoHomeForOp"),
                    LogMessage(
                        "LogHomeStop",
                        ctx,
                        "Could not reach home - stopping",
                        return_status=Status.FAILURE,
                    ),
                ],
            ),
            detect_with_retries,
            SnapBinToDetectedPose(ctx),
            Selector(
                name="ExecuteOrSkipOperation",
                memory=True,
                children=[
                    Sequence(
                        name="SkipIfNotDetected",
                        memory=True,
                        children=[
                            decorators.Inverter(
                                name="NoGraspsOrCuboid",
                                child=HasDetectedGraspsAndCuboid(ctx),
                            ),
                            MarkOperationSkipped(ctx),
                        ],
                    ),
                    Sequence(
                        name="ExecutePickAndPlace",
                        memory=True,
                        children=[
                            decorators.FailureIsSuccess(
                                name="CapturePickOutcome",
                                child=build_panda_pick_and_place_tree(ctx),
                            ),
                            HandlePickOutcome(ctx),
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
            IsPickOrderDone(ctx),
            process_one_op,
        ],
    )

    def order_done():
        if not ctx.is_moving() or not ctx.order_active():
            return True
        return ctx.next_pending_vision_row() is None

    return Sequence(
        name="HosePickOrder" if hose else "PickPlaceOrder",
        memory=True,
        children=[
            InitPickOrder(ctx, hose=hose),
            decorators.FailureIsSuccess(
                name="RunOperationsLoop",
                child=RepeatUntil(
                    name="ProcessAllOperations",
                    child=order_loop_step,
                    done_fn=order_done,
                ),
            ),
            ReportPickOrderResult(ctx),
            FinalUpdateAndGoHome(ctx),
        ],
    )


from bt_common import run_behavior_tree


def run_panda_tree(ctx, root):
    """Execute a py_trees Behavior Tree to completion and push live snapshots."""
    return run_behavior_tree(ctx, root)
