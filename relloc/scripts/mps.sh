#!/bin/bash
# CUDA MPS server for the drone's GPU processes (VIO, relloc, depth): one GPU context, so their kernels run side by side instead of
# taking turns, and each client's CUDA_MPS_CLIENT_PRIORITY orders them (0 = normal: the VIO; 1 = below normal: relloc, depth).
# Measured on the Orin NX beside the flight VIO (relloc2 review24, relloc_explained.txt 7.34 K-L, 7.35 G): without it relloc's solves
# take ~2x longer and its queue overflows; with it every request is served and the VIO's image hand-off moves +0.3-0.6 ms.
# Start it BEFORE the VIO and relloc, with the same CUDA_MPS_PIPE_DIRECTORY exported to both (and to every other GPU user); a process
# without it, or started before the server, gets its own context and time-slices with the server's. Stop it after they all ended.
# Same user for the server and every client. If the server dies, its clients lose the GPU: start it with the stack, stop it with the stack.
#   bash mps.sh start | stop | status       dirs: CUDA_MPS_PIPE_DIRECTORY (default ~/mps/pipe), CUDA_MPS_LOG_DIRECTORY (default ~/mps/log)
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-$HOME/mps/pipe} CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-$HOME/mps/log}
up() { python3 - "$CUDA_MPS_PIPE_DIRECTORY/control" <<'PY'
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)   # the MPS control socket is a seqpacket socket
try: s.connect(sys.argv[1]); print('up')
except OSError: print('down')
PY
}
case "${1:-status}" in
  start)
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if [ "$(up)" = up ]; then echo "[mps] already running ($CUDA_MPS_PIPE_DIRECTORY)"; exit 0; fi
    nvidia-cuda-mps-control -d || { echo "[mps] nvidia-cuda-mps-control -d failed"; exit 1; }
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ "$(up)" = up ] && { echo "[mps] started ($CUDA_MPS_PIPE_DIRECTORY)"; exit 0; }; sleep 0.2; done
    echo "[mps] started but its control socket does not answer"; exit 1 ;;
  stop)
    if [ "$(up)" = down ]; then echo "[mps] not running"; exit 0; fi
    echo quit | nvidia-cuda-mps-control; echo "[mps] stopped" ;;
  status)
    echo "[mps] $(up) ($CUDA_MPS_PIPE_DIRECTORY)"; [ "$(up)" = up ] && echo get_server_list | nvidia-cuda-mps-control ;;
  *) echo "usage: mps.sh start|stop|status"; exit 2 ;;
esac
