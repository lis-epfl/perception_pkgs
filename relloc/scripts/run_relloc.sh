#!/bin/bash
# Start relloc on this drone, beside the VIO (run_online_msckf). Does nothing unless RELLOC=1.
#   set -a; source relloc/config/relloc.env; set +a      # then set RELLOC=1, RELLOC_FLIGHT_DIR, RELLOC_DEST (README.md)
#   bash relloc/scripts/run_relloc.sh [--check]           # --check: print the resolved settings and exit
# Needs the ROS 2 environment of the flight workspace sourced (rclpy, px4_msgs), python3 with torch (CUDA), kornia, scipy, opencv.
# Exit codes: 0 off (RELLOC != 1) or clean stop; 1 bad settings (the message names the variable); 64 no rclpy.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "${RELLOC:-0}" != "1" ]; then echo "[relloc] off (RELLOC=${RELLOC:-unset}); set RELLOC=1 to run"; exit 0; fi
python3 -c "import rclpy" 2>/dev/null || { echo "[relloc] rclpy not found: source the ROS 2 / flight workspace setup first"; exit 64; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1   # the receiver's numerics otherwise take every core
# GPU sharing (README "GPU sharing"): relloc is a client of the CUDA MPS server the stack starts before the VIO (scripts/mps.sh start; the
# same CUDA_MPS_PIPE_DIRECTORY as the VIO), below the VIO: CUDA_MPS_CLIENT_PRIORITY=1 (RELLOC_MPS_PRIORITY). The C worker process of the
# pipelined receiver inherits it. CPUs: RELLOC_CPUS (default 4-7) at nice RELLOC_NICE (default 5: the VIO's threads, at nice 0-2, go first
# on a shared core). The node warns at start when it finds no MPS server.
export CUDA_MPS_CLIENT_PRIORITY=${RELLOC_MPS_PRIORITY:-1}
CPUS=${RELLOC_CPUS:-4-7}; NICE=${RELLOC_NICE:-5}
exec taskset -c "$CPUS" nice -n "$NICE" python3 "$HERE/relloc_node.py" "$@"
