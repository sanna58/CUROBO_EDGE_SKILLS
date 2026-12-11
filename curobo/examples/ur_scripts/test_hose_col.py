#!/usr/bin/env python3
"""Minimal test script to trigger the perception.py hose_collision / get_hose_cuboids action over ZMQ."""

import argparse
import json

from vision_client import VISION_ADDR, VisionClient

DEFAULT_SERVICE = "get_hose_cuboids"


def main():
    parser = argparse.ArgumentParser(description="Trigger the perception.py hose collision action over ZMQ.")
    parser.add_argument("--addr", default=VISION_ADDR, help=f"ZMQ server address (default: {VISION_ADDR})")
    parser.add_argument(
        "--service",
        default=DEFAULT_SERVICE,
        help=f"Service/action name to send (default: {DEFAULT_SERVICE}; e.g. get_hose_cuboids)",
    )
    args = parser.parse_args()

    client = VisionClient(addr=args.addr)
    print(f"Sending request to {args.addr}: {{'service': '{args.service}'}} ...")
    reply = client.request(args.service)
    print("Reply:")
    print(json.dumps(reply, indent=2))


if __name__ == "__main__":
    main()
