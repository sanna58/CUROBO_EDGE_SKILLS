#!/usr/bin/env python3
"""Measure the weight of an object held in the UR15 gripper via RTDE force/torque readings.

Workflow:
  1. Keep the robot stationary with an EMPTY gripper and press Enter to tare (zero + average baseline).
  2. Place / grasp the object in the gripper at the SAME pose and press Enter to measure its weight.
  3. Repeat to weigh more objects, enter 't' to re-tare, or 'q' to quit.

Note:
  getActualTCPForce() returns [Fx, Fy, Fz, Tx, Ty, Tz] in the robot BASE frame (N, Nm),
  so gravity acts purely along base -Z (g = 9.80665 m/s^2). Measuring at the same static
  pose before and after grasping cancels out the gripper's own gravity/payload offset.
"""

import argparse
import sys
import time

import numpy as np
from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive

ROBOT_IP = "192.168.10.12"
GRAVITY = 9.80665          # m/s^2
SAMPLE_HZ = 125            # RTDE sampling rate
DEFAULT_SAMPLES = 150      # ~1.2 s of averaging per measurement


def sample_tcp_force(rtde_r: RTDEReceive, n_samples: int, sample_hz: float = SAMPLE_HZ):
    """Collect n_samples of [Fx, Fy, Fz] (N, base frame) and return (mean, std)."""
    period = 1.0 / sample_hz
    samples = []
    for _ in range(n_samples):
        t0 = time.time()
        f = rtde_r.getActualTCPForce()[:3]
        samples.append(f)
        sleep_left = period - (time.time() - t0)
        if sleep_left > 0:
            time.sleep(sleep_left)
    arr = np.asarray(samples, dtype=float)
    return arr.mean(axis=0), arr.std(axis=0)


def tare(rtde_r: RTDEReceive, rtde_c, n_samples: int):
    """Zero the F/T sensor (if control interface is available) and record the empty baseline."""
    if rtde_c is not None:
        try:
            rtde_c.zeroFtSensor()
            time.sleep(0.3)
            print("F/T sensor zeroed via RTDEControl.")
        except Exception as e:
            print(f"zeroFtSensor() unavailable ({e}) - using software baseline only.")
    mean_f, std_f = sample_tcp_force(rtde_r, n_samples)
    print(
        f"Baseline (empty): F=[{mean_f[0]:+.2f}, {mean_f[1]:+.2f}, {mean_f[2]:+.2f}] N  "
        f"(noise std Fz={std_f[2]:.2f} N)"
    )
    return mean_f


def main():
    parser = argparse.ArgumentParser(description="Measure held object weight on a UR15 over RTDE.")
    parser.add_argument("--ip", default=ROBOT_IP, help=f"UR15 IP address (default: {ROBOT_IP})")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help=f"Samples to average (default: {DEFAULT_SAMPLES})")
    parser.add_argument("--no-control", action="store_true", help="Connect read-only (skip RTDEControl / zeroFtSensor)")
    args = parser.parse_args()

    print(f"Connecting to UR15 at {args.ip} ...")
    rtde_r = RTDEReceive(args.ip)
    rtde_c = None
    if not args.no_control:
        try:
            rtde_c = RTDEControl(args.ip)
        except Exception as e:
            print(f"RTDEControl not connected ({e}) - continuing in read-only mode (software tare).")

    try:
        if rtde_r.isProtectiveStopped():
            print("WARNING: Robot is currently in protective stop.")

        input("\nMake sure the robot is STILL and the gripper is EMPTY, then press Enter to tare...")
        baseline = tare(rtde_r, rtde_c, args.samples)

        while True:
            cmd = input("\nHold the object in the gripper at the SAME pose and press Enter to weigh ('t'=re-tare, 'q'=quit): ").strip().lower()
            if cmd == "q":
                break
            if cmd == "t":
                baseline = tare(rtde_r, rtde_c, args.samples)
                continue

            mean_f, std_f = sample_tcp_force(rtde_r, args.samples)
            df = mean_f - baseline
            # A downward gravitational load produces a negative Fz in the UR base frame
            weight_z_n = -float(df[2])
            mass_kg = weight_z_n / GRAVITY
            mass_g = mass_kg * 1000.0
            err_g = (float(std_f[2]) / GRAVITY) * 1000.0
            total_force_n = float(np.linalg.norm(df))

            print(f"  Delta Force [Fx, Fy, Fz]: [{df[0]:+.2f}, {df[1]:+.2f}, {df[2]:+.2f}] N  (|dF|={total_force_n:.2f} N)")
            print(f"  Weight (vertical -dFz):   {weight_z_n:+.2f} N")
            print(f"  Estimated Mass:           {mass_kg:+.4f} kg  ({mass_g:+.1f} g  ± {err_g:.1f} g)")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if rtde_c is not None:
            try:
                rtde_c.stopScript()
                rtde_c.disconnect()
            except Exception:
                pass
        try:
            rtde_r.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    main()
