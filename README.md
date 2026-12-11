# CUROBO_EDGE_SKILLS

UR15 + Robotiq Hand-E robotic manipulation cell for **bin pulling**, **bin picking (pick-and-place)**, and **hose picking**, built on **NVIDIA cuRobo**, **Behavior Trees (`py_trees`)**, **UR RTDE (`ur_rtde`)**, and **Viser** 3D web visualization.

---

## Repository Structure

```text
.
├── curobo/
│   ├── content/configs/
│   │   ├── robot/ur15_custom_gripper.yml   # UR15 + Robotiq Hand-E cuRobo robot config
│   │   └── scene/collision_test.yml        # Static cell cuboid obstacles
│   └── examples/
│       ├── getting_started/                # Original upstream NVIDIA cuRobo tutorials
│       └── ur_scripts/                     # All custom UR manipulation & BT scripts
│           ├── bt_common.py                # Shared py_trees base classes, RepeatUntil, GuiTreeView
│           ├── ur_motion.py                # Deterministic moveJ/moveL + IK + collision/force guards
│           ├── ur_bt_behaviors.py          # Atomic py_trees behaviors for ur_pick_place
│           ├── ur_bt_trees.py              # BT builders (GoHome, PullBins, PickOrder, HoseOrder)
│           ├── ur_pick_place.py            # YAML-configured GUI-free PickPlaceController
│           ├── ur_pick_place_gui.py        # Viser 3D GUI + live Behavior Tree panel
│           ├── ur_pick_place_bt.mmd        # Mermaid Live Editor diagram for ur_pick_place BT
│           ├── cell_config.yaml            # Robot IP, homes, speeds, force/safety/vision params
│           ├── panda_bt_behaviors.py       # Atomic py_trees behaviors for pick_place_panda
│           ├── panda_bt_trees.py           # BT builders for cuRobo + WARA DB workflow
│           ├── pick_place_panda.py         # Full cuRobo GPU MotionPlanner + WARA DB + Viser GUI
│           ├── pick_place_panda_bt.mmd     # Mermaid Live Editor diagram for pick_place_panda BT
│           ├── vision_client.py            # ZMQ REQ/REP client for bin/latch/grasp/hose vision
│           ├── robotiq_gripper.py          # Socket driver for Robotiq Hand-E gripper
│           ├── Openplx_loader.py           # OpenPLX asset parser (meshes & collision cuboids)
│           ├── wara_db.py / wara_tables.py # Postgres/TimescaleDB helpers for WARA Challenge
│           ├── DB_updates.py               # Sync Assets_library / vision tables in WARA DB
│           ├── force_control_check.py      # Interactive RTDE TCP force/torque logger
│           ├── measure_weight.py           # Measure held part mass via RTDE F/T sensor
│           ├── robot_side_capture.py       # Hand-eye calibration capture (UR + Docker camera)
│           ├── post_calib_validation.py    # Post-calibration pose validation helper
│           ├── test_hose_col.py            # ZMQ smoke test for get_hose_cuboids
│           ├── test_ur_pick_place_bt.py    # Unit tests for ur_pick_place Behavior Trees
│           └── test_pick_place_panda_bt.py # Unit tests for pick_place_panda Behavior Trees
├── ros2_ws/src/
│   ├── Universal_Robots_ROS2_Description/  # URDF/xacro & meshes for UR robots (incl. UR15)
│   └── robotiq_hande_description/          # URDF & meshes for Robotiq Hand-E gripper
└── WARA Assets/                            # OpenPLX visual/collision assets for parts & bins
```

---

## Prerequisites & Setup

### 1. Clone & Create Python Virtual Environment

Requires **Linux** (tested on Ubuntu / Jetson aarch64 with Python **3.10+** and CUDA for cuRobo GPU planning).

```bash
git clone https://github.com/sanna58/CUROBO_EDGE_SKILLS.git
cd CUROBO_EDGE_SKILLS

python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 2. Install cuRobo & Project Dependencies

```bash
# Install cuRobo in editable mode (see upstream docs for CUDA/PyTorch matching)
pip install -e . --no-build-isolation

# Install UR manipulation, Behavior Tree, GUI, vision, and DB dependencies
pip install py_trees ur-rtde viser pyzmq pyyaml scipy numpy trimesh "psycopg[binary]"
```

### 3. (Optional) ROS 2 Robot Description Workspace

Only needed if regenerating URDFs from xacro:

```bash
cd ros2_ws
colcon build
source install/setup.bash
```

---

## Configuration

### 1. Cell & Motion Configuration (`cell_config.yaml`)

Edit [`curobo/examples/ur_scripts/cell_config.yaml`](./curobo/examples/ur_scripts/cell_config.yaml) for your cell:

- **`robot.ip`** / **`robot.gripper_port`**: UR controller IP (default `192.168.10.12`) and Robotiq Hand-E port (`63352`).
- **`robot.curobo_robot_yml`** & **`scene_file`**: Absolute paths to the UR15+Hand-E robot YAML and static scene obstacles YAML.
- **`home_default` & `home_positions`**: Joint targets in degrees (`[J1..J6, gripper]`), including `*_bin_pull` and `drop_zone`.
- **`motion` / `grasp` / `hose` / `force` / `safety`**: Speed scaling, approach distances, force-guard thresholds, and collision sphere radii.
- **`vision.simulate`**: Set `true` to run offline with `simulated_grasp` dummy poses (no vision server required).

### 2. Vision Service (`vision_client.py`)

[`vision_client.py`](./curobo/examples/ur_scripts/vision_client.py) communicates over ZMQ REQ/REP with the vision service at:

- `VISION_ADDR = "tcp://localhost:5556"`
- Services used: `pull_bin` (bin center & latch point), `bin-picking`, `hose_picking`, `get_hose_cuboids`.

### 3. WARA Database (only for `pick_place_panda.py`)

Set the database host or full connection string if using the Postgres/TimescaleDB backend:

```bash
export WARA_DB_HOST=<db-ip>
# or
export WARA_DB_URL="postgresql://wara:<password>@<db-host>:5432/wara"
```

Verify connectivity:

```bash
python curobo/examples/ur_scripts/wara_db.py check
```

---

## Running the Manipulation Cell

There are **two** Behavior-Tree-based controllers in [`curobo/examples/ur_scripts/`](./curobo/examples/ur_scripts):

### Option A — Lightweight Predictable Controller (`ur_pick_place_gui.py`)

Uses [`ur_motion.py`](./curobo/examples/ur_scripts/ur_motion.py) (deterministic `moveJ`/`moveL`, pre-checked IK + collision + force guards) and [`cell_config.yaml`](./curobo/examples/ur_scripts/cell_config.yaml). **No database or GPU required.**

```bash
source .venv/bin/activate
python curobo/examples/ur_scripts/ur_pick_place_gui.py \
  --config curobo/examples/ur_scripts/cell_config.yaml \
  --port 8080
```

Open `http://localhost:8080` in your browser:
1. *(Optional)* Toggle **Vision Client** off for dry-run simulation, or keep on for live ZMQ vision.
2. *(Optional)* Toggle **Connect to Real Robot** to connect via RTDE + Robotiq Hand-E.
3. Under **Order**, set part counts and click **Place order**.
4. Click **Pull Bin** to pull the required bins and move to the viewing pose.
5. Click **Grasp** (standard pick-and-place) or **Hose Picking** (`part_d` orders with wrist-3 inspection).
6. Watch the live color-coded **Behavior Tree** and **Log** panels.

### Option B — Full cuRobo GPU Planner + WARA DB (`pick_place_panda.py`)

Uses cuRobo GPU `MotionPlanner` + shared `bin_pull_planner`, attached voxel collision spheres, OpenPLX assets, and WARA DB tables.

```bash
source .venv/bin/activate
python curobo/examples/ur_scripts/pick_place_panda.py \
  --visualize \
  --robot /home/sanna58/curobo/curobo/content/configs/robot/ur15_custom_gripper.yml \
  --scene /home/sanna58/curobo/curobo/content/configs/scene/collision_test.yml \
  --port 8080
```

Open `http://localhost:8080`, load the scene, place an order, and run **Pull Bin**, **Grasp**, or **Hose Picking**.

---

## Behavior Tree Architecture & Visualization

Both controllers are built on **`py_trees`** using shared primitives in [`bt_common.py`](./curobo/examples/ur_scripts/bt_common.py) (`ContextBehaviour`, `RepeatUntil`, `LogMessage`, `run_behavior_tree`, and `GuiTreeView`):

- **`ur_pick_place` BTs**: [`ur_bt_behaviors.py`](./curobo/examples/ur_scripts/ur_bt_behaviors.py) + [`ur_bt_trees.py`](./curobo/examples/ur_scripts/ur_bt_trees.py)
  - Diagram: [`ur_pick_place_bt.mmd`](./curobo/examples/ur_scripts/ur_pick_place_bt.mmd)
- **`pick_place_panda` BTs**: [`panda_bt_behaviors.py`](./curobo/examples/ur_scripts/panda_bt_behaviors.py) + [`panda_bt_trees.py`](./curobo/examples/ur_scripts/panda_bt_trees.py)
  - Diagram: [`pick_place_panda_bt.mmd`](./curobo/examples/ur_scripts/pick_place_panda_bt.mmd)

To view or edit either Behavior Tree visually, paste the contents of the `.mmd` file into **[mermaid.live](https://mermaid.live)**.

---

## Utility & Calibration Scripts

All located in [`curobo/examples/ur_scripts/`](./curobo/examples/ur_scripts):

| Script | Purpose |
| --- | --- |
| `force_control_check.py` | Poll and log RTDE TCP force/torque readings for calibrating force-guard thresholds |
| `measure_weight.py` | Tare empty gripper and weigh held objects via RTDE base-frame F/T readings |
| `robot_side_capture.py` | Capture synchronized UR poses + camera images (via Docker container) for hand-eye calibration |
| `post_calib_validation.py` | Validate hand-eye calibration by commanding the TCP to a detected calibration target |
| `test_hose_col.py` | Minimal ZMQ smoke test for `get_hose_cuboids` |
| `DB_updates.py` | Sync `Assets_library` and `vision` schemas/rows in the WARA database |

---

## Running Unit Tests

Both Behavior Tree suites run completely offline (no robot, GPU, vision server, or database required):

```bash
source .venv/bin/activate
pytest curobo/examples/ur_scripts/test_ur_pick_place_bt.py \
       curobo/examples/ur_scripts/test_pick_place_panda_bt.py -v
```

---

## Safety Notes

- **Emergency Stop**: Click **EMERGENCY STOP** in the Viser UI at any time to immediately halt motion and latch the stop flag. After checking the cell, click **Release E-Stop** before starting a new job.
- **Recovery vs. E-Stop**: On ordinary motion/vision failures, bin-pulling recovery rotates `wrist_3` to unhook if latched and returns home. On an E-stop or robot fault, recovery motion is skipped so the robot never moves unexpectedly.
- **Force Guard**: Linear grasp approaches zero the FT sensor, measure a baseline, and halt on force or joint-deviation contact thresholds configured in `cell_config.yaml` / `pick_place_panda.py`.