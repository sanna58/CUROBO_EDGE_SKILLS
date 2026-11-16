

import subprocess


subprocess.run([
    "docker", "exec",
    "anygrasp_realsense",
    "python",
    "/home/anygrasp/get_rgb.py",
    "-o" "/home/shared_data/4.png", 
], check=True)