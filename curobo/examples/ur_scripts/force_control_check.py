#!/usr/bin/env python3
"""
UR15: move linearly down (base -Z) and print the flange force/torque value
over RTDE until the controller throws a protective stop.

Requires:  pip install ur_rtde
Tested concept with: ur_rtde (SDU Robotics) and Polyscope 5.x / PolyScope X (e-Series / UR15)

!!! SAFETY !!!
- The robot WILL move. Keep the E-stop in reach and the workspace clear.
- Start with a low speed and a small max distance.
- The protective stop is triggered by the robot's own safety configuration
  (Installation -> Safety -> Tool force limit etc.). The script does not
  trigger it, it only detects it and reports the last force values.
"""

import sys
import time

from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive

# ---------------------------------------------------------------- settings
ROBOT_IP = "192.168.10.12"   # <-- change to your UR15 IP
SPEED = 0.03                 # m/s   tool speed while moving down (keep low!)
ACCELERATION = 0.1           # m/s^2
MAX_TRAVEL = 0.20            # m     max distance to move down from start pose
LOOP_HZ = 125                # read rate (RTDE on e-Series runs at 500 Hz max)
LOG_FILE = "force_log.yaml"  # .yaml or .txt (same content), None to disable logging
ZERO_FT_SENSOR = True        # zero the force reading before moving
# -------------------------------------------------------------------------


def main():
    print(f"Connecting to {ROBOT_IP} ...")
    rtde_c = RTDEControl(ROBOT_IP)
    rtde_r = RTDEReceive(ROBOT_IP)

    if rtde_r.isProtectiveStopped():
        print("Robot is already in protective stop. Clear it on the teach pendant first.")
        sys.exit(1)

    if ZERO_FT_SENSOR:
        try:
            rtde_c.zeroFtSensor()   # zeroes the F/T reading (needs the sensor/estimate)
            time.sleep(0.2)
            print("Force sensor zeroed.")
        except Exception as e:
            print(f"Could not zero force sensor (continuing): {e}")

    start_pose = rtde_r.getActualTCPPose()          # [x, y, z, rx, ry, rz]
    target_pose = list(start_pose)
    target_pose[2] -= MAX_TRAVEL                    # straight down in base frame
    print(f"Start Z: {start_pose[2]:.4f} m  ->  target Z: {target_pose[2]:.4f} m")

    log = None
    if LOG_FILE:
        # Written as plain text (valid YAML), one line per sample, flushed
        # immediately so the data survives even if the script dies.
        log = open(LOG_FILE, "w")
        log.write(f"# UR15 force log, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.write(f"robot_ip: {ROBOT_IP}\n")
        log.write(f"speed_m_s: {SPEED}\n")
        log.write(f"start_z_m: {start_pose[2]:.5f}\n")
        log.write("force_order: [Fx_N, Fy_N, Fz_N, Tx_Nm, Ty_Nm, Tz_Nm]\n")
        log.write("samples:\n")
        log.flush()

    last_force = None
    stopped_by_protective = False
    t0 = time.time()
    period = 1.0 / LOOP_HZ

    try:
        # asynchronous=True -> returns immediately, so we can read force while moving
        rtde_c.moveL(target_pose, SPEED, ACCELERATION, True)

        while True:
            loop_start = time.time()

            # Force/torque at the TCP/flange: [Fx, Fy, Fz, Tx, Ty, Tz]  (N, Nm)
            force = rtde_r.getActualTCPForce()
            z = rtde_r.getActualTCPPose()[2]
            last_force = force
            t = time.time() - t0

            print(f"t={t:7.3f}s  z={z:8.4f} m  "
                  f"Fx={force[0]:8.2f}  Fy={force[1]:8.2f}  Fz={force[2]:8.2f} N")
            if log:
                f_str = ", ".join(f"{v:.3f}" for v in force)
                log.write(f"  - {{t_s: {t:.4f}, z_m: {z:.5f}, force: [{f_str}]}}\n")
                log.flush()

            # --- protective stop detection ---
            if rtde_r.isProtectiveStopped():
                stopped_by_protective = True
                print("\n*** PROTECTIVE STOP detected by controller ***")
                break

            # --- other end conditions ---
            if rtde_r.isEmergencyStopped():
                print("\n*** EMERGENCY STOP detected ***")
                break
            if not rtde_r.isConnected():
                print("\nRTDE connection lost.")
                break
            if rtde_c.getAsyncOperationProgress() < 0:
                # movement finished (reached target) without a protective stop
                print("\nTarget reached without protective stop.")
                break

            sleep_left = period - (time.time() - loop_start)
            if sleep_left > 0:
                time.sleep(sleep_left)

    except KeyboardInterrupt:
        print("\nInterrupted by user, stopping robot.")
    except Exception as e:
        # When a protective stop happens the control script on the robot is
        # aborted, so ur_rtde calls may raise -- treat that as the end of the move.
        print(f"\nException during motion: {e}")
        try:
            stopped_by_protective = rtde_r.isProtectiveStopped()
        except Exception:
            pass
    finally:
        if last_force is not None:
            print("\nLast force reading before stop "
                  "[Fx, Fy, Fz, Tx, Ty, Tz]:")
            print("  " + ", ".join(f"{v:.2f}" for v in last_force))
        if stopped_by_protective:
            print("Protective stop confirmed. Release it on the teach pendant "
                  "(or via the Dashboard server) before moving again.")
        else:
            try:
                rtde_c.stopL(2.0)
            except Exception:
                pass
        try:
            rtde_c.stopScript()
        except Exception:
            pass
        try:
            rtde_c.disconnect()
            rtde_r.disconnect()
        except Exception:
            pass
        if log:
            log.write(f"protective_stop: {str(stopped_by_protective).lower()}\n")
            if last_force is not None:
                f_str = ", ".join(f"{v:.3f}" for v in last_force)
                log.write(f"last_force: [{f_str}]\n")
            log.close()
            print(f"Force log saved to {LOG_FILE}")


if __name__ == "__main__":
    main()