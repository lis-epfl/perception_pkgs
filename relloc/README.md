# relloc — relative localization between drones

relloc estimates, on every drone, where each other drone's VIO world lies in its own VIO world. It is relloc2's "General Route"
(2026-09/10), run live beside the VIO. Every 0.25 s (4 Hz since 2026-11-30; 0.2 s before) a drone sends a packet of its image features:
500 keypoints per camera, most with depth from its own motion. Each receiver matches a peer's packet against its own keyframes and solves
the relative pose on its GPU. It locks on two agreeing solves, then maintains the estimate with one solve per second.

Since 2026-11-30 the node runs the setup measured on the Orin NX beside the flight VIO (relloc2 review24 round GL, relloc_explained.txt
7.34-7.35, 7.38): the GPU shared through a CUDA MPS server with relloc below the VIO, the XFeat backbone in INT8 on both DLA cores, a pipelined
receiver (up to 3 requests in flight, the solve's CPU part in a worker process), each received keyframe solved against the nearest own
keyframe first, keyframes at 4 Hz. Section "GPU sharing and the receiver"; every part can be switched back (table below).

Off by default: nothing runs unless `RELLOC=1`.

## Turning it on

On every drone, beside `run_online_msckf`:

```bash
source /opt/ros/humble/setup.bash; source ~/ros2_swarmnxt_ws/install/setup.bash   # rclpy + px4_msgs
set -a; source relloc/config/relloc.env; set +a              # ROS 2 between the drones, in domain 100 (section "Between the drones")
export RELLOC=1 RELLOC_FLIGHT_DIR=~/flight_nxt3            # the drone's deploy_vio.py folder
export RELLOC_6DOF=1                                        # optional: the 6-DoF output drives the lock (section below)
python3 relloc/scripts/build_xfeat_engine.py --dla         # once per drone: XFeat's backbone in INT8 on both DLA cores (~3 min)
python3 relloc/scripts/build_xfeat_engine.py               # optional, once per drone: the GPU (fp16) engine, the fallback
bash relloc/scripts/mps.sh start                            # BEFORE the VIO starts (section "GPU sharing and the receiver")
bash relloc/scripts/run_relloc.sh --check                   # prints the resolved settings (xfeat engine, mps server, receiver) and exits
bash relloc/scripts/run_relloc.sh                           # MPS client priority 1, cpus 4-7, nice 5 (RELLOC_CPUS / RELLOC_NICE)
```

On the swarm-nxt stack the VIO runs in namespace `vio`: set `RELLOC_POSE_TOPIC=/vio/poseimu` (the default `/poseimu` receives nothing
there), `RELLOC_FLIGHT_DIR=~/vio_calib/current` and `RELLOC_LOG_DIR=$ROS_LOG_DIR/relloc` (collected with the flight's logs).

Raw UDP instead of ROS 2: `export RELLOC_TRANSPORT=udp RELLOC_DEST=192.168.1.106:47800,192.168.1.110:47800` (the other drones, or
255.255.255.255:47800).

| flag | default | what it does |
|---|---|---|
| `RELLOC` | 0 | 1 = run. Otherwise `run_relloc.sh` exits at once |
| `RELLOC_6DOF` | 0 | 1 = the 6-DoF output decides when an estimate is withdrawn and is the primary `transform`; 0 = the 4-DoF output (relloc2's deployed configuration). Both are published either way |
| `RELLOC_ID` | last number of the hostname | this drone's number, 0-255; it is in every datagram |
| `RELLOC_FLIGHT_DIR` | required | the flight folder: `kalibr_imucam_chain.yaml`, the lens terms (`OV_NONRADIAL` in its `flight_stiffness.env`), camera topics (`cam_topic0..3` of `estimator_flight.yaml`) |
| `RELLOC_TRANSPORT` | ros2 | how the datagrams travel between the drones: `ros2` (one best-effort ROS 2 message per datagram on `/relloc/dg/d<RELLOC_ID>`) or `udp` (raw UDP to `RELLOC_DEST`). Section "Between the drones" |
| `RELLOC_ROS_DOMAIN` | 100 |  ros2: the ROS domain of the datagram topics, joined by every drone's relloc and nothing else; empty = the node's own domain, and the fleet's domain_bridge must forward the topics |
| `RELLOC_ROS_DEPTH` | 128 | ros2: history depth of the datagram topics (at least 72: two bursts of 36 datagrams) |
| `RELLOC_DEST` | 255.255.255.255:47800 | udp: where the datagrams go: the other drones as `host:port,...` (unicast), or the broadcast address |
| `RELLOC_PORT` | 47800 | udp: the port this drone listens on |
| `RELLOC_TAKEOFF_DZ` | 0.5 | the take-off latch: VIO height in m above its first pose. Every keyframe from the first VIO pose is processed (the first keyframes sent have triangulation partners from the ground and the start of the climb); packets leave, and the drone's own keyframes enter its receiver, from the latch on. -1 = no latch: the drone sends from its first VIO pose, also on the ground |
| `RELLOC_TAKEOFF_HOLD_S` | 0 | seconds after the latch before the drone sends packets and solves |
| `RELLOC_PARMIN_DEG` | 6 | parallax floor in deg: a point gets a distance only if its views differ by at least this angle. The same at take-off, in flight and for the depth memory (section "Take-off and parallax floor") |
| `RELLOC_MEM_SHARED` | 1 | one depth memory for the rig (the default since 8 Dec 2026): a camera with fewer than 100 fresh points matches against the stored points of all cameras, not only its own, so a yaw in a hover keeps the depths (each stored point goes to one keypoint at most; section "Take-off and parallax floor"). 0 = one memory per camera, the behaviour before |
| `RELLOC_C1` | 0 | 1 = the C1 lock rule (section "The C1 lock rule"): the single-solve rule with C1's numbers, a depth-aware pool of the last 5 s of matches, and a repeated-texture bit that each drone sends in one extra datagram per keyframe. 0 = the rule set by `RELLOC_SOLO`. Turn it on on every drone at once |
| `RELLOC_SOLO` | 1 | with `RELLOC_C1=0`: 1 = the SOLO lock rule (section "The SOLO lock rule", the default since 10 Dec 2026): one solve whose 6-DoF translation sigma is <= 2.5 mm + 1 mm x its margin locks. 0 = the round-15 rule of `rule15.py`, as flown before |
| `RELLOC_XFEAT_ENGINE` | auto | `auto`: XFeat's backbone runs on both DLA cores, two images on each (`~/relloc_engines/xfeat_b2n_800x1280_dla0_int8.engine` + `..._dla1_int8.engine`, from `build_xfeat_engine.py --dla`; else the pair built before 1 Dec 2026, `xfeat_b2_...`, whose helper process then runs above the VIO: `RELLOC_XFEAT_PROC`) when both exist; else on DLA core 0 alone (`xfeat_b4n_800x1280_dla0_int8.engine`, `--dla --single`, or the older `xfeat_b4_...`); else on the GPU (`xfeat_b4_800x1280_fp16.engine`, `build_xfeat_engine.py`); else in PyTorch with a warning. An engine that does not load falls back to the next. `dla2` / `dla` / `gpu`: that engine (required); `torch`: PyTorch; a path, or two joined by `+`: those engines (a file name with `_dla<k>` runs on DLA core k) |
| `RELLOC_DLA_CORE` | from the engine name | the DLA core of a single DLA engine (0 or 1) |
| `RELLOC_KF_HZ` | 4 | keyframes per second (the image sets on a 1/RELLOC_KF_HZ grid: at 30 Hz cameras 4 Hz keeps 7 and 8 sets apart in turn). 5 = before 2026-11-30 |
| `RELLOC_PIPELINE` | 1 | 1 = the pipelined receiver (section "GPU sharing and the receiver"); 0 = one solve at a time in the receiver thread, as before 2026-11-30 |
| `RELLOC_NFLIGHT` | 3 | pipelined receiver: requests in flight (one per stage) |
| `RELLOC_C_PROC` | 1 | pipelined receiver: 1 = the solve's CPU stage in a worker process (its own GIL), 0 = in a thread of the node |
| `RELLOC_RX_STREAM_PRIO` | -1 | pipelined receiver: CUDA stream priority of its stages (0 = the lowest; the sender's stream has the highest). -1 keeps a lower-priority GPU user (depth) below relloc's solves |
| `RELLOC_NEAREST_FIRST` | 1 | while a peer is searched, a received keyframe is solved against the own keyframe nearest in time first, and against the other own keyframes within +-0.25 s only if that solve gave a pose with at least `RELLOC_NEAREST_MIN_INL` (8) inliers. 0 = all of them at once, as before 2026-11-30 |
| `RELLOC_TRI_PAD` | 0 | 80 = the sender's triangulation product on rows of 80 numbers (64 + 6 + zeros) instead of 70: about 12 ms less GPU per keyframe on the Orin, but not bit-exact (the product's fp16 rounding changes and a few matches tie differently: the parity hash changes on the workstation and on the Orin). 0 = the evaluated product |
| `RELLOC_SCHED_BLOCK` | 1 | host threads that wait for the GPU sleep instead of spinning on a core (no result changes) |
| `RELLOC_MPS_PRIORITY` | 1 | `run_relloc.sh`: relloc's CUDA MPS client priority (1 = below the VIO's 0) |
| `RELLOC_XFEAT_PROC` | 1 | XFeat's image stage in its own process, `live/xfeat_proc.py` (section "GPU sharing and the receiver"). `1` (the arrangement chosen for flight on 1 Dec 2026): with any DLA engine. With the engines built since 1 Dec 2026 (`xfeat_b2n_...`) the helper takes the node's own MPS priority: there is nothing to protect, the receiver just no longer shares its process with the stage (first lock about 0.1 s earlier than with the stage in the node, 0.7 GB more memory). With a DLA engine built before 1 Dec 2026 (`xfeat_b2_...`, TensorRT's own image normalisation inside) the helper runs at MPS client priority 0, above the VIO: that engine inside the node can freeze the GPU. `auto`: a helper only for those old engines, and only when an MPS server is found and the node's client priority is above 0. `0`: never (not safe with the old engines beside the VIO: the node warns at its start). `RELLOC_XFEAT_PROC_PRIO`: the helper's MPS priority by hand. `RELLOC_XFEAT_PROC_TIMEOUT` (3 s): a request not answered in that time is an error for that keyframe; the node never sends a signal to the helper |
| `RELLOC_CPUS` / `RELLOC_NICE` | 4-7 / 5 | `run_relloc.sh`: the cores relloc (and its C worker) may use, and its nice value |
| `RELLOC_LOG_DIR` | ~/relloc_logs | one `relloc_<id>_<time>.jsonl` per run |
| `RELLOC_TX_DUMP` | empty (none) | a file: every keyframe this drone sends, with its datagrams, send time and pose, and its calibration (`live/dump.py`; `test/play_pair.py --ghost` plays it). Keyframes are sent from the take-off latch until relloc stops (after a landing too): about 10 MB per minute |
| `RELLOC_RX_DUMP` | empty (none) | a file: every datagram this drone receives (keyframes, heartbeats, calibrations), with its arrival time and the topic it came on (`live/dump.py`). It adds no traffic: the node writes what it receives anyway. About 2.5 MB per minute per drone it receives keyframes from at 1 Hz, 10 MB at 4 Hz; heartbeats and calibrations 0.1 MB. Both dumps are written by a thread of their own: when the disk falls behind, records are dropped (census and stop line: `dumps`), relloc never waits; an existing file is kept (the new one gets the time appended) |
| `RELLOC_POSE_TOPIC` | /poseimu | the VIO pose (`run_online_msckf`, PoseWithCovarianceStamped; `RELLOC_POSE_MSG_TYPE=nav_msgs/msg/Odometry` for an odometry topic) |
| `RELLOC_IMU_TOPIC` | `imu_topic` of the folder's `estimator_flight.yaml`, else /fmu/out/sensor_combined | the gyro (px4_msgs SensorCombined; `RELLOC_IMU_MSG_TYPE=sensor_msgs/msg/Imu` for an Imu topic). Needed: see "What it needs" |
| `RELLOC_CAM_TOPICS` | from the flight folder | comma list of the four camera topics, if `estimator_flight.yaml` has no `cam_topic0..3` |

Less often needed: `RELLOC_TOPIC` (output prefix, `relloc`), `RELLOC_PEERS` (accept only these drone numbers; with ros2 also the only
peer topics subscribed, otherwise every `/relloc/dg/d<k>` seen is subscribed, looked up every 2 s), `RELLOC_MAX_QUEUE_S` (a
solve that waited longer than this is dropped, 1.0), `RELLOC_SIM_TIME=1` (replays), `RELLOC_TD_S` (camera-IMU time offset; default the
chain's `timeshift_cam_imu`).

## What it needs

- **The VIO running**, with this drone's flight folder. relloc reads the VIO pose (`/poseimu`, about 7.5 poses per second in flight) and
  sends it in every packet header. The build must publish poses on the ground (at or after dc8d058: `ros2 topic hz /poseimu` about 28 Hz
  standing): without them the node has no ground keyframes, and the first keyframes of the climb have no triangulation partners. The
  replays used a build with the slow-flight switches (a8808ea: `strings <ws>/install/ov_msckf/lib/libov_msckf_lib.so | grep OV_MSCKF_ROWS`).
- **A flight folder calibrated with the drone's current camera driver.** relloc takes every pose at image stamp + the chain's t_d. Since
  15 Oct the driver stamps the capture time (t_d about 0); the June calibrations have -39 to -47 ms. A folder calibrated on an
  arrival-stamped recording and flown with the capture-stamp driver puts every pose about 40 ms off (4 cm at 1 m/s), in relloc and in
  the VIO. `run_relloc.sh --check` prints `td_s`: a few ms with the current driver.
- **The PX4 IMU.** The VIO publishes a pose after each filter update. Between two poses the drone turns by up to several degrees, so relloc
  propagates the attitude from the last VIO pose with the gyro, as relloc2 did for every evaluated number. Without the gyro the attitude
  is interpolated between poses: in a 45-s replay of the test below the 4-DoF value of a solve was then off in tilt by 1.0-1.1 deg
  (median), against 0.70-0.73 deg with the gyro on the same 45 s. The census line reports `gyro_attitudes` and `slerp_attitudes`.
- **Python** on the drone: torch with CUDA (the JetPack wheel), kornia, tqdm (imported by XFeat), scipy, opencv-python, PyYAML; TensorRT
  for the engine. No colcon build. `--check` does not import torch, kornia, tqdm or TensorRT: check them with
  `python3 -c 'import torch, kornia, tqdm; print(torch.cuda.is_available())'`.
- **A restart before every take-off.** The latch fires once per process: after a landing the drone would keep sending ground packets
  from its descent. Check that one relloc runs per drone (`pgrep -af relloc_node.py`): a second process with the same drone number
  breaks every pair with that drone without an error.
- **A link between the drones.** One drone sends about 43 kB per keyframe (36 datagrams of at most 1,200 B), 214 kB/s = 1.7 Mbit/s, plus
  60-B estimate messages and a 749-B calibration message per second; over ROS 2 about 6-8 % more airtime (section "Between the drones").
  relloc2's radio specification: residual loss below 5 %, loss bursts shorter than 8 datagrams. With UDP: on Wi-Fi a broadcast frame goes
  at the network's basic rate, which can be too slow: prefer the unicast list.

## GPU sharing and the receiver

Measured on an Orin NX at the fleet's 612-MHz GPU cap beside the flight VIO (GPU KLT tracking, NVJPG decode), with relloc2's worst case
of one drone: its own sender at 4 Hz, two peers searched (their keyframes at 4 Hz) and two maintained at 1 Hz (relloc2 review24 GL,
relloc_explained.txt 7.34 J-L and 7.35 G; harness GL/orin/zse and GL/orin/tdm):

- Without MPS the VIO and relloc are two GPU contexts that take turns on the GPU: relloc's solves took 1.3-2x longer and only 67-80 % of
  the searches were served (0.9-s waits), with the GPU idle a quarter of the time. Pinning the VIO to other cores changed nothing.
- **CUDA MPS server** (`scripts/mps.sh start`), the VIO at client priority 0 (the default), relloc at 1 (`run_relloc.sh` sets it): one
  context, the VIO's kernels first. Start the server before the VIO and give every GPU process the same `CUDA_MPS_PIPE_DIRECTORY` (the
  script's default `~/mps/pipe`); a process started before the server, or without that variable, gets its own context. Same user for all.
  If the server dies its clients lose the GPU: start and stop it with the stack. `--check` reports whether the node found a server.
- **Pipelined receiver** (`RELLOC_PIPELINE=1`, live/pipe.py): one solve = three stages on their own threads and CUDA streams, P (the two
  sides' rays and descriptors), G (prefilter + LighterGlue) and C (correspondences, RANSAC, 6-DoF refinement; in a worker process,
  live/cworker.py), up to 3 requests in flight; results reach the lock rule in the order the requests were taken. The two halves are
  orin_dump.solve line for line (checked field by field against it: `RELLOC_PIPE_CHECK=1 RELLOC_NFLIGHT=1` runs the serial solve beside
  every pipelined one and logs `pipe_check`). Measured: every search and maintenance request served, none stale, the sender never late;
  relloc's response +18-28 ms over relloc alone; the VIO's image hand-off +0.3-0.45 ms (p50).
- **XFeat's backbone on the DLA** (INT8, the first and last layers on the GPU; `build_xfeat_engine.py --dla`): GPU busy in the worst
  case 0.62 instead of 0.72-0.74; locks form from the same keyframe pairs, lock time equal or better; the VIO's cost unchanged in the
  worst case and halved in the lock trials (measured with the backbone on DLA core 0). The keypoints move (INT8): 86 % within 1 px of the
  fp16 GPU engine's. The host polls an event while the DLA works (a stream sync there keeps the GPU's load counter busy). Since
  2026-11-30 the backbone runs on both DLA cores, two images each, at the same time: its keypoints, scores and descriptors are identical
  to those of the single-core engine (160 of 160 images), the backbone takes 69 instead of 108 ms per keyframe on an idle board, the sender
  ~45 ms less (see "Tested"), at +0.02-0.03 GPU busy (each engine runs its first and last layers on the GPU).
- **The image normalisation is done in torch, not by TensorRT** (engines `xfeat_b2n_...`, `build_xfeat_engine.py --dla` since 1 Dec
  2026). The DLA cannot do XFeat's first step, the normalisation of the image, and TensorRT runs it on the GPU in front of each DLA
  engine. Its main kernel has 16 thread blocks of 768 threads, every thread place of the GPU's 8 processors, and the blocks wait
  for each other inside the kernel (each adds 1 to a counter and loops until it reads 8, the blocks of its image): a block that
  is placed before the others of its image loops and keeps its place. CUDA turns the MPS client priority into the launch group
  of every kernel (priority 0: group 4 on a high-priority stream, 7 on a default one, the VIO's; priority 1: 10 / 37 / 63) and
  the GPU serves lower groups first. With that kernel in a client BELOW the VIO the GPU can stop for every client, the VIO
  included, with no error: in each of the 8 freezes that were captured, such a kernel had been launched and never ended, and VIO
  kernels launched within a fraction of a millisecond of it never ended either (review24/latency/RESULT.txt section 9; a
  two-program reproducer in review24/latency/freeze/repro). The reading: the kernel gets only part of its blocks placed, a kernel
  of the client above is served before the missing ones, and it cannot run on processors that looping blocks hold.
  The engines are therefore built from the same graph cut after the normalisation (`core/data/xfeat_b2n_800x1280.onnx`, input
  `img_norm`, same INT8 scales) and `live/xfeat_dla.py` normalises in torch with ordinary kernels: in double precision, rounded to
  half precision, which is what TensorRT's kernel hands on (in plain single precision 3 % of the keypoints move). Compared with
  the engines that hold TensorRT's normalisation on every camera set of two whole flights: keypoints, scores and descriptors
  identical in 6,611 of 6,616 images; in the other 5 images 2-4 % of the keypoints differ. In the freeze test at the worst timing:
  0 freezes in 14 runs (10,625 runs of the stage) against 11 of 18 runs with the engines that hold the kernel; with a hand-written
  kernel of the same kind put back in front of the new engines 6 of 6 runs froze, with the same kernel minus its wait 0 of 6. The VIO's latency
  is unchanged. The stage takes 5-10 ms longer, and with the stage in the node's process the first lock came about 0.09 s later
  than with the old engines (median of 6 runs against 12); the steady state +4 to +8 ms. In the helper process of the next
  item (the default) that delay of the first lock is gone.
  Rebuild the engines on every drone (`build_xfeat_engine.py --dla`, 1.5 min each).
- **The image stage in its own process** (`live/xfeat_proc.py`, `RELLOC_XFEAT_PROC`, on by default: the arrangement chosen for
  flight on 1 Dec 2026). The node hands the four images to a helper process and gets keypoints, scores and descriptors back
  through shared memory: the numbers of the in-process stage, exact copies.
  With the engines built since 1 Dec 2026 the helper runs at the node's own MPS priority. It takes the stage out of the node's
  Python process, which the receiver otherwise shares with it: image to first lock 0.31 s [0.25-0.35] in 26 runs against 0.39 s
  [0.27-0.50] in 18 runs with the stage in the node. On one recorded peer the first lock came 0.16 s earlier in every run (5.83 s
  in 9 runs against 5.98 s in 7). On the other one the lock is completed by one of two successive keyframes of the peer, 0.2 s
  apart, in every arrangement (numerical noise in the VIO's poses decides which: `review24/latency/RESULT.txt` 9h), and there the
  helper showed no advantage. The VIO's latency stayed where it is (90th percentile 16.4-19.0 ms in 9 whole flights against
  16.0-18.3), 0.7 GB more memory. In 40 runs beside the VIO (19 whole flights, 16,584 keyframes): no stall; 34 locks graded
  against motion capture, none wrong. `RELLOC_XFEAT_PROC=0` keeps the stage in the node.
  With engines built before 1 Dec 2026 (`xfeat_b2_...`, TensorRT's normalisation inside; `RELLOC_XFEAT_ENGINE=auto` takes them
  when the new ones are missing) the helper runs at MPS client priority 0 on high-priority streams (group 4, the first: nothing
  is served before the kernel's blocks) and the node keeps priority 1 for everything else. No freeze in 12 whole flights; but
  the stage's GPU part is then served before the VIO: +2 to +9 ms on the VIO's frame-to-pose time at the 90th percentile
  (median unchanged). Rebuilding the engines removes that.
  The GPU-only engine (`build_xfeat_engine.py` without `--dla`, the node's last fallback) still holds TensorRT's normalisation
  kernel. It did not freeze in 22 test runs, but it is not covered by the helper: the node warns at its start when it runs
  below another MPS client. Do not run a TensorRT engine whose kernels wait for each other in an MPS client that is below
  another client (`review24/latency/freeze/sass.py` finds such kernels in a running process).
- **Nearest first** and **4 Hz** cut the receiver's work. In relloc2's replays (GL/sched) the nearest-first rule took 31-58 % fewer
  LighterGlue solves per searched peer; lock recall -0.0 points on the drones' recordings (one wrong lock against none), -0.7 on EuRoC,
  ~0 on TUM-VI and UZH-FPV; lock time unchanged. 4 Hz was the user's choice for the GPU load (relloc2 KS2: about a third less load).
- CPUs: the VIO's critical threads should not share cores with relloc. relloc2's measurement put the VIO on cores 0-3 (`OV_AFFINITY=0-3:0-3`)
  and relloc on 4-7. On the swarm-nxt stack the PX4 agent runs on CPU 0 (FIFO 98) and the UART interrupt on CPU 1, which is why its VIO
  runs with `OV_AFFINITY=0-7:4-7`; there relloc on 4-7 at nice 5 (the default of `run_relloc.sh`) leaves the VIO's threads first on a
  shared core. Compare the VIO's latency files with and without relloc before relying on it in flight.

## Outputs

Per peer `<id>`, under `relloc/peer<id>/`, while the own lock holds:

| topic | type | content |
|---|---|---|
| `transform` | geometry_msgs/TransformStamped | the primary output (`RELLOC_6DOF`): `global` <- `peer<id>/global`. It maps a point of the peer's VIO world (e.g. its `/poseimu` position) into this drone's VIO world |
| `transform_4dof` | TransformStamped | rotation about gravity + translation (relloc2's deployed output) |
| `transform_6dof` | TransformStamped | full rotation + translation |
| `transform_confirmed` | TransformStamped | pair mode, 4-DoF: published only while the pair is confirmed (on every change and with every peer header, 5 Hz): the average of this drone's estimate and the inverse of the peer's (`RELLOC_CONFIRM_FUSE=1`), else this drone's estimate. The stream to use for avoidance between drones; silent = no agreed transform |
| `position` | geometry_msgs/PointStamped | the peer's position in its last packet header (5 Hz), mapped by `transform`; stamped with the peer's keyframe time on this drone's clock |
| `relloc/status` | std_msgs/String (JSON, 1 Hz) | per peer: status, confirmed, both estimates, the relative tilt of the 6-DoF one, lock and withdraw counts |

Status: `searching`; `provisional` (own lock); `confirmed` (the peer's own, independent estimate agrees with this drone's within
`RELLOC_CONFIRM_CM` / `RELLOC_CONFIRM_DEG`, 7 cm / 1 deg, at the peer's position); `adopted` (the peer locked first and its estimate is
shown inverted, in the status only). relloc2's rule for consumers: act on `confirmed` (`transform_confirmed`), display or seed from
`provisional`. Graph mode has no pair protocol: there `checked` in the status `graph` takes the place of `confirmed`. The transforms are published when they change (one maintenance solve per second). `position` lags the peer
by the packet's age (about 0.1-0.3 s); a consumer that needs the peer's current position needs its pose stream (relloc2: a 10-Hz pose +
velocity stream, or a velocity in the packet header; not part of this package).

**Confirmation (pair mode; since 3 Dec 2026).** Both drones of a pair search and lock independently, and each sends its own estimate
to the other. `RELLOC_CONFIRM_MODE=continuous` (default): the two estimates are compared at every change of either and at every new
peer header (the peer moves, and a yaw difference grows with the distance); `confirmed` holds only while they agree within 7 cm / 1 deg
and is revoked at the first disagreement, the withdrawal of either lock or a VIO restart; it returns as soon as they agree again. `once`
= the rule up to dc17349 (confirmed at the first agreement, then held until the own lock ends; then 20 cm / 2 deg). The maintenance
blends each new solve into the estimate with weight `RELLOC_MAINT_WEIGHT` 0.5 (0.7 before) and withdraws the lock when a single
solve lands farther than `RELLOC_WITHDRAW_CM` / `_DEG` 10 cm / 1 deg from it (20 cm / 2 deg before; the same maintenance serves graph
mode's own edges; with `RELLOC_6DOF=1` the 6-DoF maintenance keeps its own 20 cm / 2 deg and weight 0.7).
Both drones of a pair must run the same commit and settings (the confirmed stream depends on both). Tested in
relloc2/review24/graphlock/limits (28 h of our drones' pairs both ways, round-15 whole-horizon simulator; held-out TUM-VI): share of
the use more than 10 cm off 3.5 -> 1.46 %, more than 20 cm off 0.13 -> 0.016 %, no episode of 1 s or more over 20 cm (47 before),
transform available 94.5 % of the locked time (99.9 % before) with the withdrawal at 20 cm / 2 deg; at 10 cm / 1 deg: 1.35 / 0.016 %,
available 92.2 %, correct locks withdrawn ~117 times per hour (7 at 20 cm; a single solve lands more than 10 cm from the held estimate in
about 3 % of correct solves: median 3.9 cm, 99th percentile 11.9 cm); TUM-VI held-out > 20 cm 0.092 -> 0.120 %. Confirmation 8 cm gives
96.5 % and 1.53 / 0.016 %, 10 cm 98.3 % and 1.61 / 0.015 % (withdrawal 20 cm / 2 deg).

The log has one JSON object per line: `own_kf` (every keyframe: pose, height above the first pose, 3-D points, timing, sent or not),
`takeoff` (the latch), `peer_kf` (every received header), `solve` (every solve: inliers,
margin, 4-DoF and 6-DoF values), `lock`, `withdraw`, `output`, and a `census` every 5 s. With the drones' motion capture this is enough
to grade a flight offline.

Every `own_kf` line of the log carries `prof`, where the keyframe's time went (ms): `pose` (the wait for a VIO pose newer than the
keyframe), `dec` (JPEG decode), `up` (image upload), `xf` (XFeat's backbone, incl. the DLA), `kp` (keypoints back and their rays; `unproj`
the CPU part), `kf` (triangulation and packet), `sync`, `cpu` (the sender thread's own CPU). A keyframe set that arrives while one waits
replaces it (`kf_dropped_busy` in the census): the sender keeps up when `wait_ms + proc_ms` stays under the keyframe period (250 ms).

## Between the drones

Every datagram travels on its own, best effort: per keyframe 36 of at most 1,200 B, a 60-B estimate message 5 times per second, a 749-B
calibration message once per second. A lost datagram costs the 54-56 keypoints it carries, never the keyframe. `RELLOC_TRANSPORT` picks
the carrier:

- `ros2` (relloc.env): one ROS 2 message per datagram, `std_msgs/msg/UInt8MultiArray`. Each drone publishes `/relloc/dg/d<RELLOC_ID>` and
  subscribes to `/relloc/dg/d<k>` of every peer: the drones of `RELLOC_PEERS`, or every such topic it sees (looked up every 2 s). QoS
  best effort, keep last `RELLOC_ROS_DEPTH` (128), volatile, on both sides.
- `udp`: one UDP datagram per datagram to every address of `RELLOC_DEST`, received on `RELLOC_PORT` (the previous default).

relloc2's study of ROS 2 for this traffic (review24/ros2: two network namespaces with netem loss and rate limits, Fast DDS 2.6.11 as in
the fleet) set the design:

- One best-effort message per datagram delivered the same share of keypoints as raw UDP under every loss condition: 89.1-89.8 % against
  89.9-90.4 % at 10 % independent loss; 0.40 % of the keyframes lost against 0.41 % with 10 % loss in bursts. It adds no loss, and no
  reliability either.
- One message per keyframe (43 kB, the usual ROS way) is lost with any of its 30-34 fragments: at 10 % loss 1.6-3.3 % of the keyframes
  arrived. RELIABLE with default timers does not rescue it, because its repairs arrive after the 0.19-s decode window. Keep one message
  per datagram and best effort.

Domains (`RELLOC_ROS_DOMAIN`):

- `100` (relloc.env): the datagram topics live in domain 100, in a second DDS participant inside relloc's process. Every drone's relloc
  joins it and nothing else does; the cameras, the VIO and PX4 stay in the drone's own domain (its number). One domain shared by
  everything would mix the drones' identically named topics (`/fmu/in/*`, `/poseimu`, the cameras). No bridge is needed. Why 100: it is
  no drone number and not the ground station's 0, and it lies within 0-101, the IDs whose DDS ports (for 100: 32400-32649) stay below
  Linux's ephemeral ports. Drone numbers must be unique within it: two groups flying on one network need two values.
- empty: the topics live in each node's own domain and the fleet's domain_bridge forwards them, as it does `traj_full`. In swarm-nxt's
  `ansible/templates/drone_bridge_config.yaml.j2`, beside the `traj_full` loop (needs best effort and a depth of at least 72; not tested,
  domain_bridge is not installed on the test workstation):

```yaml
{% for drone in groups['drones'] %}
{% set drone_num_id = drone | regex_replace('\.local', '') | regex_search('[0-9]+$') %}
{% if loop.index0 != current_drone_idx %}
  /relloc/dg/d{{ drone_num }}:
    type: std_msgs/msg/UInt8MultiArray
    to_domain: {{ drone_num_id }}
    qos:
      reliability: best_effort
      durability: volatile
      history: keep_last
      depth: 128
{% endif %}
{% endfor %}
```

What ROS 2 costs against raw UDP:

- **Latency:** the study measured +1.0-1.4 ms per keyframe at 24 Mbit/s and +3.6-5.6 ms at 6 Mbit/s: the time to send the extra headers.
  This version on the workstation, over loopback UDP (relloc2 `review24/ros2tx` bench): a back-to-back burst is complete after 0.79-0.82
  ms against 0.25 ms; with the datagrams spaced as at 24 Mbit/s each one arrives 0.035 ms after its send against 0.01 ms.
- **Airtime:** 1.10-1.12 times the payload against 1.036, +6-8 %: the RTPS and CDR headers add 88-91 B per datagram.
- **Receive CPU per peer:** the study's receiver, one callback per message, took 15.4 ms per keyframe on the Orin with the datagrams
  spaced at 24 Mbit/s (7.7 % of one core), against 0.91 ms (0.46 %) for UDP. The receive thread here waits on a bare wait set, drains every
  subscription after each wake-up and slices the payload out of the serialized message. On the workstation it takes 2.1 ms per keyframe
  spaced and 0.85 ms in bursts, against 0.7 and 0.3 ms for UDP; the study's receiver took 8.3 and 5.7 ms there. Not measured on the Orin;
  scaled by the study's Orin / workstation ratio (1.85, spaced), about 4 ms per keyframe, 2 % of one core per peer (an estimate).
- **Sender:** 2.7 against 0.48 ms per keyframe on the Orin (study); here 1.7 against 1.1 ms on the workstation (bursts).
- **Discovery:** Fast DDS's default, multicast on the Wi-Fi. In the study (Fast DDS and Cyclone) every one of 298 trials found the
  peer; under loss Fast DDS's first usable keyframe came after 1.06 s (median), 5.06 s at most. Without RELLOC_PEERS the node looks for
  peer topics every 0.25 s for its first 10 s, then every 2 s.
- **Not tested, to check on the drones before a flight relies on it:**
  - rclpy's publish keeps Python's interpreter lock while Fast DDS sends (synchronous publication). If the send buffer fills on a
    congested radio, every relloc thread waits; raw UDP gives up after 0.2 s. On the drones' Wi-Fi with three drones, compare with
    `RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS`.
  - A receive thread that stalls for more than ~0.7 s loses the oldest datagrams of each peer (depth 128) without a counter.
  - Outages longer than Fast DDS's 20-s lease: relloc2's outage study used UDP.
  - The study's 1,400-B cap for discovery messages over a lossy radio is not applied (Fast DDS defaults).

The wait set is rclpy's internal `_rclpy.WaitSet`, built as rclpy's own executor builds it. If an rclpy lacks it, the node falls back to
an executor (`receive` in the start log's `transport` event) with the same drain, at the higher CPU cost.

In flight, the census line shows `ros2_rx`, `ros2_tx`, `ros2_drop`, `ros2_err` and `ros2`: the subscribers matched to the own topic
(`readers`: one per peer that listens to this drone) and, per subscribed topic, the datagrams received with their DDS latency (reception
minus source time: the one-way delay when the drones' clocks agree) and the take lag of the receive thread, p50 / p90 / max in ms.
`rx_peer` gives, per peer and for both transports, the datagrams received by kind (`kf`, `est`, `cal`) and node15's drops (`late`: after
the keyframe was decoded; `dup`, `stale`, `bad`).

## Graph mode (RELLOC_GRAPH=1)

On by default since 4 Dec 2026 (`RELLOC_GRAPH=1`, needs `RELLOC_TRANSPORT=ros2`, the default transport). `RELLOC_GRAPH=0` = pair mode,
the default before: every drone subscribes to every other drone's keyframes, searches every peer, and the pair protocol gives
`confirmed` / `transform_confirmed` (graph mode: see Merge mode below; with `RELLOC_GRAPH_MERGE=0` while every edge on the path is checked,
see Two-way check). In graph mode each drone runs the shared-lock graph decided on 17-18 Nov 2026 (relloc2 explain 8.11), with best-guess
settings: the strategy study that was to choose them was paused (30 Nov). Since 15 Dec 2026 its transforms come by default from merge mode
(below: all live locks at once, `RELLOC_GRAPH_MERGE=1`); the paths, the loop test and the checked marks of the transforms described here
are what `RELLOC_GRAPH_MERGE=0` uses. Topics, heartbeats, locks, ranking, jobs and the two-way check are the same in both.

- **Topics** (in `RELLOC_ROS_DOMAIN`): `/relloc/ctl/d<id>` carries the calibration (once per second) and the heartbeat, and every drone
  subscribes to every other drone's (no pair-protocol messages in graph mode: see Two-way check). `/relloc/kf4/d<id>` carries every keyframe, `/relloc/kf1/d<id>` every 4th (about 1 per second).
  A drone subscribes to another drone's 4-Hz topic while searching it, to its 1-Hz topic while updating it, and to neither otherwise: the
  subscription is the request, so keyframes go only to the drones that asked. A switch keeps the old subscription until the new one
  delivers (at most 1.5 s). Two drones on the ad-hoc link (30 Nov, rt_match test): a new subscription delivered after 8-12 ms (median),
  26-93 ms (p99), 0 timeouts in 600, also under radio load like 6 drones taking off.
- **Heartbeat**: 10 Hz (`RELLOC_HB_HZ`) on the control topic, and at once (at least 50 ms apart; no spacing with `RELLOC_EVENT_SHARE=1`) when an own lock is made, refreshed or
  dropped: drone, VIO epoch, session, position in its own VIO world, radio MAC, its live locks (37 B + 35 B per lock: transform, time since
  it was made and last refreshed, yaw sigma, checked mark 0 / 1 / 2 = unchecked / checked / two-way disagreement, inliers). Heartbeat version 3
  since 4 Dec 2026 (the mark's value 2; version 2 since 2 Dec 2026, when the inliers were added):
  a drone on an older commit does not read it and is not read, so in graph mode all drones of a flight must run the same commit.
- **Locks are edges**, used at once by every drone that hears them (no reverse-lock confirmation needed); one lock serves both directions.
  An edge lives `RELLOC_GRAPH_TTL_S` (10 s) after its last refresh (an agreeing maintenance solve). An own lock not refreshed in time is
  dropped and its pair searched again when needed. Edges to a drone whose VIO restarted are not used.
- **Ranking** of the drones heard in the last second: on an ad-hoc (IBSS) interface (`RELLOC_GRAPH_RANK=auto` finds it; or
  `RELLOC_RADIO_IF`) by signal (`iw ... station dump`, smoothed over 1 s) above `RELLOC_GRAPH_THR_DBM` (-80), with
  `RELLOC_GRAPH_HYST_DB` (3 dB) of hysteresis on the top 4. Infrastructure Wi-Fi (the AmpliFi) gives no signal per drone: there the
  nearest drone number comes first.
- **Jobs**, from the top 4 (`RELLOC_GRAPH_TOP`): at most 2 searches (`RELLOC_GRAPH_SEARCH`) of drones outside my graph and at most 2 updates
  (`RELLOC_GRAPH_UPDATE`) of members of my graph among the 4; searches go below the 4th when fewer than 2 of the 4 are outside my graph. No
  search timeout, cooldown or rotation. An update of a member I hold no lock on is a 1-Hz search that may lock it. Maintenance takes any
  peer keyframe at least 0.75 s after the previous one (a 1-Hz stream arrives at any phase; node15 `maint_free`).
- **Loops** are checked after use: every triangle of live edges with an unchecked edge, residual at the three drones' positions
  <= `RELLOC_GRAPH_LOOP_CM` (20; 25 until 4 Dec 2026) and <= `RELLOC_GRAPH_LOOP_DEG` (2): its edges are checked; otherwise ONE edge is dropped (an own lock
  with node15 `drop_lock`, another drone's ignored from then on). Which one (`RELLOC_GRAPH_DROP=q`, the default since 2 Dec 2026): the
  edge with the largest yaw sigma / sqrt(inliers), an edge that is already checked counting half. The yaw sigma is the median of the
  lock's solves, the inliers the largest count among them; the three edges are compared on the yaw sigma alone when an inlier count is
  unknown. `RELLOC_GRAPH_DROP=sigma` is the rule before (the largest path sigma, below). The failed loop is logged with the three
  scores (`q`) and checked marks (`chk`).
- **Two-way check** without messages: graph mode runs node15 without the pair protocol (no 60-B estimate messages; the per-peer status
  stays `provisional`). Each drone compares its lock of B with B's own lock of it, read from B's heartbeat, at every change of either:
  within `RELLOC_CONFIRM_CM` / `_DEG` (7 cm / 1 deg, the pair-mode confirmation limit; 20 cm / 2 deg until 4 Dec 2026) at B's position
  (the pair protocol's test, `rule15.est_agree`). Continuous since 4 Dec 2026, like pair mode's confirmation: re-checked at every change
  of either lock and at least once a second at B's latest position; each drone decides its own edge. Agreement checks it; a disagreement
  makes it unchecked (heartbeat mark 2, and a passed triangle cannot check it) until they agree again; when B's lock of A goes, the
  two-way part of A's mark goes too (a passed triangle's mark stays). A drone drops its own triangle mark on another drone's edge when the
  owner revokes it. Before 4 Dec 2026 the check ran once and a disagreement changed nothing. `checked` in the status `graph` (every edge on the path checked, by this or by a triangle) takes the place of `confirmed`,
  and `transform_confirmed` carries the graph's transform while it is checked (at once, then at 5 Hz; since 4 Dec 2026).
- **Paths**: the transform to every drone in the graph is composed along the least summed sigma, a checked edge's sigma counting half
  (`RELLOC_GRAPH_PATH=sum_chk`, default since 4 Dec 2026; `sum` = plain summed sigma, the default before; `hops` = fewest edges, `conf` =
  the best worst edge), sigma = 3 cm x clip(the lock's median yaw sigma / 0.05, 0.5, 3) + 0.25 cm per second since its last refresh (an
  assumed model; drones drift about 3 cm in 12 s). relloc2 review24/graphlock/limits (replayed three- and six-drone encounters): `sum_chk`
  is never worse on the share more than 20 cm off and better where wrong locks occur (six drones, TUM-VI weak rule 0.42 -> 0.39 %),
  neutral on our drones. The status `sigma` stays the plain summed sigma.
- **Blacklist**: a drone ignores (owner, lock id) of edges a failed loop here picked (another drone's lock can only be ignored, not
  dropped) and of locks their owner lists as dropped. A drone's entries are forgotten when its session changes: a restarted node numbers
  its locks from 1 again (until 4 Dec 2026 the others ignored its new locks until its numbering passed the old one).
- **Outputs**: `<prefix>/peer<k>/transform` and `transform_4dof` for every drone in the graph (own lock, adopted = another drone's lock
  inverted, or chained), `transform_6dof` for own locks, `position` at 10 Hz from the heartbeats. The status JSON adds `graph` (top 4,
  searches, updates, live edges, per drone kind / hops / checked / sigma, counters, signal per drone on ad-hoc); the log adds `graph_edge`,
  `graph_drop`, `graph_loop`, `graph_pair`, `graph_jobs`, `output_graph`; the census `graph`.
- **Why this drop rule** (relloc2 review24/graphlock/dropedge, explain 8.12; 2 Dec 2026): the recorded solves of emulated three-drone
  encounters replayed through the lock rule, the maintenance and this graph code. Our own drones never fail a loop (20,798 tested), so
  they cannot rank rules; with locks like theirs in simulated triangles the old rule is right 96-98 % of the time and the new one
  within a point of it. Where loops do fail (one look-alike place in TUM-VI with the rule as flown; many wrong locks from a weakened
  lock rule on TUM-VI and EuRoC) the rule names the wrong edge at the first failed loop in 94 / 89, 92 / 93 and 68 / 77 % (graph jobs /
  every pair searched at the full rate), the old rule in 89 / 40, 47 / 19 and 40 / 30 %. The yaw sigma shows an ordinary bad lock, the
  inliers a look-alike one (clean geometry, few matches); the checked mark sits on the wrong edge in 0-15 % of those loops and on a
  correct one in 33-95 %. Counting a checked edge half, not last, avoids protecting a slightly wrong lock that passed one of its two
  triangles at take-off. The maintenance still removes most wrong locks by itself (60-82 %). Not changed and seen in the same test: with
  both drones of a pair holding a lock of each other only one of the two locks enters a triangle; two locks of opposite direction that
  agree are checked and a triangle of checked edges is not tested (two look-alike locks agree); a two-way disagreement changes nothing.
- **Why these settings**: path `sum`: one lock beats a chain of two (2.4 vs 4.1 cm in the graph study) and it weighs freshness; loop
  25 cm / 2 deg: correct drone triangles reach 10.9 cm / 0.57 deg at p99 (graph study Table 3), the margin covers 10 s of unrefreshed drift,
  and the gross wrong locks (0.7-1.9 m look-alikes) are far above; 20 cm / 2 deg since 4 Dec 2026, provisional until the tightening study
  (relloc2 review24/graphlock/limits/loopcut): a passed triangle now feeds `transform_confirmed`, and in the replays correct triangles
  reach 11.6 cm at p99 on our drones (largest 18 cm), 9.2 cm on TUM-VI (15 cm), 15.6 cm on EuRoC (20.5 cm); hysteresis 3 dB: heading alone moves the signal 3-6 dB (18 Nov bench);
  threshold -80 dBm: the bench links at 2-6 m were -62 to -73 dBm.
- `RELLOC_LOCAL_LOCALHOST=1` (with its own `RELLOC_ROS_DOMAIN`): the node's own ROS 2 context is localhost-only, its radio context is not, so
  only relloc's radio part announces itself on the radio. Not tested with the flight stack.
- Tests (30 Nov; the drop rule 2 Dec): `test/test_graph.py` (36 checks: transforms, heartbeat, own edges, adoption, chains, the three path rules, loops
  and which edge a failed one drops,
  the two-way check, expiry, epochs, ranking, hysteresis, jobs); the transport with real ROS 2 on one computer (discovery, requests, the 4 -> 1 Hz switch without
  a gap, 1 Hz = every 4th keyframe). Orin NX (612 MHz, both DLA cores, MPS), live nodes on recorded flights in graph mode
  (relloc2 review24/orinfinal raw/og2):
  - two drones (s3 nxt3 + nxt6): heartbeats ~970 each way, none lost; each searched the other at 4 Hz, locked it (+1.75 / +2.07 s after
    take-off) and moved to the 1-Hz update (subscription switched without a gap); nxt6 knew nxt3 at +1.85 s by adopting nxt3's lock,
    0.1 s after it; maintenance on the 1-Hz stream refreshed the locks about once a second; against motion capture: locks 1.55 / 1.79 s
    after the first packet, 4.1 / 6.1 and 4.0 / 6.6 cm (p50 / p90), no wrong lock, no withdrawal (legacy mode on the same play: 1.83 /
    1.72 s, 4.0 / 7.2 and 3.6 / 7.1 cm). After the locks each drone receives a quarter of the keyframes.
  - three drones taking off together (s1 nxt3 + nxt6 + nxt10): every drone knew both others 2.1-2.3 s after take-off, often first through
    an adopted or chained transform; the triangle checks passed (no false failure); when nxt6's recording ended its edges expired after
    10 s and the others searched it again.
  - the same with one search at a time (RELLOC_GRAPH_SEARCH=1): each drone learned the third one through a chain of two locks
    (+2.1 to +2.4 s) and then locked it directly through its 1-Hz update (+3.0 to +3.7 s).
  - without the pair protocol (raw/og3, the same two plays): no estimate message sent or received; every two-way check from the
    heartbeats passed within 0.1 s of the pair's second lock (1.6-7.5 cm, 0.06-0.32 deg; no disagreement). Two drones: locks 1.51 /
    1.58 s after the first packet, 4.2 / 7.2 cm (p50 / p90) both ways, no wrong lock or solve, no withdrawal. Three drones: every drone
    knew both others within 2.2 s of take-off; the triangle checks passed.

### Merge mode (RELLOC_GRAPH_MERGE=1, the default since 15 Dec 2026)

Added 15 Dec 2026 (relloc2 explain 8.47-8.53; review24/graphlock/limits/acc, RESULT.txt parts 11-15), the default since the same day
(explain 8.54); `RELLOC_GRAPH_MERGE=0` = one path per drone with the loop test, the graph mode before. With `RELLOC_GRAPH_MERGE=1` the
graph gives the transform to every drone from ALL live locks at once instead of along one path. Locks, heartbeats, expiry, ranking,
jobs, the maintenance and its withdrawal are as above, and the heartbeat is unchanged: drones with and without merge can fly together
(each derives its own transforms from the same heartbeats). What changes:

- **Fit.** The drones tied to mine through live locks (a plain search, no costs); between them the newest lock of every owner on every
  drone, both directions of a pair as two locks. A lock's position sigma is 3 cm + `RELLOC_GRAPH_MERGE_AGE_CMS` (1 cm/s) x the time
  since its last refresh, its yaw sigma 0.3 deg per 3 cm of that: a lock nobody refreshes fades (a twentieth of a fresh lock's weight
  at 10 s), a fresh one counts fully at once. Weighted least squares over the drones' worlds (yaw, translation; mine fixed): a lock asks
  that its peer's current position maps to the same point through the owner and through the peer, and that the yaws add up. Started
  from two linear solves (all yaws on the unit circle, then all translations; no path is used), then Gauss-Newton until the step is
  below 1e-7 (at most 10 steps). Redone every 0.2 s and at once when a lock is made or gone (a refreshed lock's new value enters at the
  next 0.2 s). Where the locks give one route only, the transform is the chain of those locks.
- **Limits.** The lock farthest beyond its limit, `RELLOC_GRAPH_MERGE_CM` (15) from the fit at its peer's position or
  `RELLOC_GRAPH_MERGE_DEG` (1) in yaw, is left out and the fit redone, one lock at a time (0 = that limit off; at most 16 per fit). Left
  out is not dropped: the owner goes on maintaining the lock, it stays in the heartbeats and it is tried again at every fit. A lock that
  is a drone's only tie is never left out. Both limits are needed with a fit: without them a wrong lock is averaged in.
- **No loop test, no path, no mark in the transforms.** No lock is dropped or ignored because of a triangle; `RELLOC_GRAPH_PATH`,
  `RELLOC_GRAPH_LOOP_CM` / `_DEG` and `RELLOC_GRAPH_DROP` are unused. The two-way check still sets the heartbeat's mark.
- **`checked` / `transform_confirmed`**: the drone is tied to mine by two routes that share no lock, made of locks within
  `RELLOC_GRAPH_MERGE_CONFIRM_CM` / `_DEG` of the fit (empty = half of `RELLOC_CONFIRM_CM` / `_DEG`, i.e. 3.5 cm / 0.5 deg: two locks
  of a pair are confirmed when they agree as closely as the two-way check asks, 7 cm / 1 deg; a loop of three locks when it closes
  within about 10 cm / 1.5 deg). A transform that hangs on one lock, on a choice between two disagreeing locks, or on locks that the fit
  keeps but that do not agree closely is published on `transform`, not on `transform_confirmed`.
- **Safety.** A position that is not finite or beyond 10 km (a VIO that ran away) counts as its world's origin; a lock with a non-finite
  or absurd value is not used; a fit that fails or does not converge is replaced by the last good one for 2 s, then by the chain along
  the freshest locks, with nothing confirmed (`graph_merge_fail`, logged at most once a second; never seen in the replays or live).
  With the switch off nothing new is read, checked or run.
- **Outputs and log.** Per drone: `kind` own (my lock of it is in the fit) / adopted (its lock of me is) / chained, `hops` locks away,
  `sigma` the RMS distance of the kept locks from the fit, `locks` in the fit, `left_out`. Log: `graph_merge` when the set of locks left
  out changes (owner, lock id, drone, distance, yaw difference, drones with two routes); `output_graph` at a change of route, mark or
  locks and every `RELLOC_GRAPH_MERGE_LOG_S` (1 s; 0 = every fit). Start record: `graph.merge`; status: `graph.merge`. With
  `RELLOC_6DOF=1` the primary transform of an own lock stays that lock's 6-DoF estimate.
- **Cost** (Orin NX, one core at 1.98 GHz, single-threaded BLAS; the graph step alone, N drones each holding K own locks refreshed
  once a second, 20 steps and 10 heartbeats a second): ms of CPU per second of flight per drone, merge off / on: 4 drones with 2 locks
  each 3.5 / 7.5, 6 drones 4.8 / 8.6, 10 drones 7.7 / 11.1 (3 locks each 9.7 / 12.7; one 40-cm wrong lock 7.3 / 18.0: each lock left
  out costs one more fit), 16 drones 12.5 / 15.7; one fit 1.0 / 1.4 / 2.0 ms with 4 / 10 / 16 drones, 5 fits a second. Live on the
  Orin (three nodes of session s1 on one board): 8.4-11.6 ms per second per node with merge, 5.4-6.5 without. The first version
  (c68e80b) took 13.2 / 19.8 / 35.5 / 47.3 / 70.5 / 65.9 ms in the same cases; since then the fit runs on arrays, every solve by its
  normal equations (np.linalg.lstsq only as a fallback) and the only ties come from one bridge search, with the same outputs to
  rounding (relloc2 explain 8.53). The outputs change more often than without merge (each fit moves every transform a little: 4.8-6.5
  against 0.8-1.6 times a second per node with three drones), so `publish_graph` runs more often.
- **What it was tested on.** Replays of recorded solves through the lock rule, the maintenance and this graph code (relloc2
  review24/graphlock/limits/acc; six drones from three recordings of session s1, 17-s encounters; all six from the start / arrivals
  staggered over 8 s; limits and age rate chosen on one seed, numbers below from the other):
  - accuracy, share of the time a transform is more than 10 cm off, flown code -> merge: healthy drones 2.1 / 1.5 % -> 0.9 / 0.4 %;
    seconds (of the window after the event) a touched pair is more than 10 cm or 1 deg off or without a transform: a lock 40 cm wrong
    1.7 / 0.2 -> 0.0 / 0.2 s; a lock turned 3 deg 4.5 / 0.3 -> 0.0 / 0.2 s; a 30-cm jump of the VIO of a drone nobody updates
    1.1 / 5.9 -> 1.0 / 1.3 s; of a drone everybody updates 1.2 / 1.3 -> 1.2 / 1.2 s; a drone drifting 6 cm/s: its pairs more than
    10 cm off 34.7 / 30.6 % -> 27.6 / 23.0 %; TUM-VI rooms 1 / 4 / 5: median 2.07 / 2.09 -> 1.91 / 1.84 cm; EuRoC V1: every method
    10-12 cm (the locks themselves), the limits fitted to our rig cost 0.2-0.4 point there.
  - `transform_confirmed`: healthy drones, confirmed 92.5 / 94.2 % of the time (flown 52.7 / 93.6 %), of those 0.65 / 0.30 % more
    than 10 cm off (flown 1.41 / 1.33 %); summed over seven stress cases (wrong locks, jumps, drift), pair-seconds confirmed AND more
    than 20 cm off 1,299 (flown 4,148). Worse than flown: after a 30-cm jump of a drone nobody updates with all drones from the start
    (3.1 against 2.6 s per encounter). Under a 6-cm/s drift it confirms less often (57 / 70 % against 68 / 88 % of the time) and far
    fewer wrong transforms (1.1 / 0.5 against 13.5 / 7.2 s).
  - this code against the tested prototype on 4.3 million graded transforms: within 0.017 mm, except 58 transforms at 45 instants
    where a drone's only ties were two disagreeing locks and the two versions dropped a different one (none of them confirmed); the
    fit without a path equals the fit started from the best path within 0.04 mm on 215,469 fits. The faster fit (15 Dec) against
    c68e80b on the same replays: the same marks in all 5.06 million rows, the same graded errors except 17 rows (12 encounters, wrong
    locks with staggered arrivals) where two disagreeing locks of the same age tie exactly and the two codes leave out a different one
    (none confirmed).
- **Live** (15 Dec, workstation, four nodes of session s1 on localhost, ROS 2, test-only GPU settings, four runs each way; two live runs
  of the same code differ in the locks they make, so pairs are compared): no error, no failed fit; more than 10 cm off 15.8 / 15.8 /
  15.8 / 9.3 % without merge and 9.5 / 6.6 / 0.3 / 9.7 % with it (most runs make one lock 21 cm off); more than 20 cm 0.3 % in every
  run without, 0 % in every run with; confirmed 87-96 % of the time without, 67-89 % with (four drones give fewer second routes than
  six). On the Orin NX (15 Dec; three live nodes of session s1 on one board, GPU at 612 MHz, ROS 2, engines by auto; two runs each of
  merge off, merge on with c68e80b and merge on with the faster fit): no error, no failed fit, nothing more than 20 cm off; more than
  10 cm off 1.8 / 3.6 % without merge, 0.9 / 1.4 / 2.0 / 1.6 % with; confirmed 95.9 / 96.7 % of the time without, 92.0-96.3 % with.
  Not done: a flight.
- **Known weak points.**
  - Two disagreeing locks as a drone's only ties: no majority. The fit follows the fresher lock: right after a jump of a VIO, wrong
    when a wrong lock keeps being made anew (a look-alike place); with two equally fresh locks the choice is arbitrary. Never seen on
    healthy drones in 200 replayed encounters; up to 3 % of the fits under a drift or on EuRoC. Such a transform is NOT confirmed.
  - After a jump of a VIO the locks made before it stay in the fit until they are refreshed, withdrawn, left out or expire.
  - The limits (15 cm, 1 deg) fit this rig's locks; a rig with noisier locks needs wider ones.
- **Tests**: `test/test_graph_merge.py` (67 checks: the chain, the optimum against an independent optimiser, age weights in position and
  yaw, limits, height, several wrong locks, only ties, loops behind an only tie, confirmation, expiry / withdrawal / VIO restart /
  duplicate locks, cadence, bad positions and locks, failed fits, a mixed fleet). With the switch off the graph is the same as before
  byte for byte: 100 random six-drone encounters x 5 settings, 360,000 steps (every heartbeat, subscription, output, counter, log line).

## Latency (RELLOC_FAST, on by default)

On by default since 2 Dec 2026 (until then it had to be asked for with `RELLOC_FAST=1`). `RELLOC_FAST=0` turns the whole set off: the
node then computes the same numbers in the same order as it did up to 5ecf991. (It keeps a few more counters and log fields, and one
change acts with every setting: when the node's clock steps back by more than 1 s, its periodic duties start over at once instead of
waiting until the clock has caught up.) The settings below (relloc2 review24/latency, 30 Nov - 2 Dec 2026) can each be set on their
own, e.g. `RELLOC_INTAKE=0`. The start summary and `--check` print them (`latency`). ALL DRONES OF A FLIGHT MUST RUN THE SAME SETTING,
so update a fleet together: a receiver takes the other drone's sender delay to be its own (`_peer_time`), so one fast and one slow
drone would misjudge each other's keyframe times by the difference (about 0.1 s).

**What is measured.** From the image of the newest keyframe a lock uses to the moment every other drone has the transform through that
lock (graph mode: its heartbeat arrived and their graph gave the transform). The exposure is the camera delay earlier (the June
recordings stamp the arrival, 39-47 ms after the exposure). Also: how long after take-off every drone has the transform.
| bench (Orin NX, GPU 612 MHz, both DLA cores, MPS; replays at real time) | `RELLOC_FAST=0` (as 5ecf991) | default | runs |
|---|---|---|---|
| two nodes on one board (nxt3 + nxt6, s3) | 1250 ms [800-1324] | 381 ms [347-517] | 5 / 8 |
| the same drones, session s2 | 878 ms | 419 ms | 2 / 2 |
| one node beside the flight VIO + a recorded peer | 1009 ms [890-1127] | 312 ms [242-366] | 2 / 18 |
| three drones, flight-like, per pair | 1492 ms [1381-1785] | 419 ms [268-550] | 6 / 12 pairs |
| two nodes, PAIR mode (`RELLOC_GRAPH=0`; the node's default until 4 Dec 2026): each drone's own lock of the other | 1234 ms [1139-1440] | 470 ms [385-553] | 3 / 3 (6 locks each) |
| the same, whole flight | 1205 ms [1146-1264] | 497 ms [487-508] | 1 / 1 |
| one node beside the flight VIO + a recorded peer, PAIR mode | 1129 ms (against a fast recorded peer) | 337 ms [322-340] | 1 / 3 |

Median [min-max]. The first four rows are in graph mode (`RELLOC_GRAPH=1`); the pair-mode rows were measured on 2 Dec 2026 with the
fast setting as the default (in pair mode the steady refresh age went from 603 ms [559-644] to 324 ms [298-351]). Every drone has
the transform 0.75 s after take-off instead of 1.76 s (flight-like bench, graph mode). Accuracy against the
motion capture is unchanged: no wrong lock in any run; first-lock error 3.8 / 6.7 cm (p50 / p90, 62 pairs) against 4.1 / 7.2 cm
(30 pairs); held error 3.9 against 3.7 cm. The sender's packets are bit-identical to 5ecf991's. With `RELLOC_POSE_LATE=0` (the
sender waits for the pose first, as before) the flight-like figure was 320 ms [309-555] against a peer in the images-first order.

**The GPU freeze beside the VIO (found during these tests, 1 Dec 2026; diagnosed the same day, fixed since the commit after
5ecf991).** The image stage as it was up to 5ecf991 (`live/xfeat_dla.py` with the DLA engines built until then) could stop for good
while it waited for the DLA engines, and the VIO, which
shares the GPU through the MPS server, stopped with it; it came in 6 of 18 whole-flight replays with `RELLOC_FAST=1` and in 0 of 12
with the pose-first order, which only meets the bad timing less often. Cause: TensorRT's normalisation kernel in front of each DLA
engine has thread blocks that wait for each other, and relloc ran below the VIO (section "GPU sharing and the receiver"). Fix:
engines without that kernel (`build_xfeat_engine.py --dla`), the normalisation in torch, and the image stage in a helper process
(`RELLOC_XFEAT_PROC`, default 1), which with engines built before runs above the VIO. `RELLOC_XFEAT_PROC=0` with the old engines gives
the old behaviour back and is NOT safe beside the VIO at `RELLOC_MPS_PRIORITY=1`. Record: `review24/latency/RESULT.txt` section 9.

**Where the time went before.** (1) The C stage (RANSAC worker process) scores hypotheses with a TorchScript kernel that is compiled
during its first calls: 0.3 s, 0.5 s, 0.1 s and 0.1 s for the first four solves after start, 0.02 s afterwards, and the first lock is
made of exactly those solves, queued behind each other. (2) The inputs of a solve (the two sides: decoded packet, rays, descriptors on the GPU)
were built inside the solve, 60-150 ms for the own side with twelve small host-to-device copies. (3) The rclpy executor took 0.34 of a
core for the node's inputs (about 1 ms of interpreter time per callback at 120 images and 190 IMU messages per second), and every
thread of the node waits for the same interpreter lock. (4) The sender waited for the VIO pose after the keyframe before it started on
the images (the estimator publishes 7.5 poses per second in flight). (5) A lock reached the other drones at the next 50-ms graph step
and 10-Hz heartbeat.

**The settings** (all only move work in time, or build the same numbers another way; "check" = a switch that builds both ways on every
call and counts the differences):

| setting | what it does | why the numbers stay |
|---|---|---|
| `RELLOC_C_WARM=6` | the C worker solves six synthetic jobs at start (live/pipe_synth.py; the kernel is slow for four) | RANSAC is seeded per call and every job sets its own rig and thresholds; one real job run eight times in a fresh worker returned the same numbers on every call (measured on one job: the kernel's compiled form is the one state that carries over) |
| `RELLOC_EVENT_SHARE=1` | the graph steps at once when a lock is made or lost and when a heartbeat changes an edge, and the heartbeat leaves at once (no 50-ms spacing); finished solves are handled first in a receiver pass; the sender wakes the receiver. The last two also act without the graph | the same step, earlier |
| `RELLOC_EVENT_LOOP=1` | the receiver loop sleeps until a datagram, an own keyframe, a finished stage, the next graph step or heartbeat (at most 50 ms; 20 ms without the graph; 3 ms while a received keyframe is incomplete). Needs EVENT_SHARE, the ros2 transport and the pipelined receiver; otherwise it does nothing | timing only |
| `RELLOC_PREP=1`, `RELLOC_OWN_EARLY=1` | a prep thread builds side B when a keyframe is decoded and, while a drone is searched, side A when the own keyframe is sent; each is built once and reused | the same function on the same packet; solves only read the sides |
| `RELLOC_FAST_SIDE=1` | sides with three host-to-device copies instead of twelve; the own packet's decoded form straight from the encoder (`Codec.twin_v3`); the own rays from a table of every whole pixel (98 MB) | per-camera arithmetic unchanged; check `RELLOC_FAST_SIDE_CHECK=1` |
| `RELLOC_FAST_DEC=1` | received packets decoded once per camera instead of once per datagram | check `RELLOC_FAST_DEC_CHECK=1` |
| `LG_FAST_OUT=1` | the matcher's results in two device-to-host copies instead of about eighteen | check `LG_FAST_OUT_CHECK=1` |
| `RELLOC_RAY_LUT=1` | the sender's pixel -> ray from the same table (11 ms less per keyframe) | check `RELLOC_RAY_LUT_CHECK=1` |
| `RELLOC_POSE_LATE=1` | while the VIO publishes, the sender starts on the images at once and asks for the VIO pose after XFeat (`wait_ms` in the log is then the image wait only) | the pose no longer depends on the asking time (`VioBuffer(bias_at_pose=True)`: the interval that ends at the first pose at or after the keyframe, with the gyro bias as it was at that pose, which is what an on-time sender uses; exact when the gyro samples up to the keyframe instant are in the buffer, which they are after XFeat, while an on-time sender may still lack the last ones. A keyframe exactly on the stamp of the first pose after a VIO start gets no pose, asked on time or late) |
| `RELLOC_IMU_RAW=1` | the gyro read from the serialized PX4 message | the first 200 messages are compared with the deserialized ones; at the first difference the node warns and reads deserialized messages from then on |
| `RELLOC_INTAKE=1` | images, IMU and VIO pose are taken by one thread from a wait set (as live/transport.py takes the datagrams) instead of by the rclpy executor; falls back to the executor when this rclpy has no such wait set | the same messages to the same handlers |

**Checked on the Orin** (the final files, every check switch on, replays of the June recordings; two nodes on one board and one node
beside the flight VIO): 0 differences in every check: ray table on 1,428 keyframes, the two sides on 153 builds, the decoder on 77
received keyframes, the matcher's output on 490 calls, the gyro on 200 messages per node. The pose rule is tested on the workstation
(`test/test_latency.py`: asked 0 to 3 poses late, at instants on a pose stamp and 1 us, 60 ms and 130 ms before one, across a VIO
restart: equal to the on-time answer in every case). What is not bit-reproducible between two runs is the replay itself, with or
without these settings: which image sets become keyframes when one is skipped, and messages the transport drops (0.2-2 % of the IMU and
pose messages with two nodes on one board), so two runs are compared by their statistics.

**Accuracy** (mocap, the same recordings): 0 wrong locks in every run, baseline and fast. Whole flights with two nodes (185 s and
212 s): held error 3.8-4.6 cm median / 7.0-8.4 cm p90 before, 4.1-4.5 / 6.6-7.8 cm with `RELLOC_FAST=1`; rotation 0.63-0.77 deg
median in both; solves more than 20 cm off 5 of 709 before, 8 of 717 with it (none of the 8 would be used for a lock).

**What did not help** (measured, not in the code): a two-stage sender (the stages contend with the receiver), a shorter interpreter
switch interval, one long sleep before the DLA polls, two solves' camera pairs in one matcher call (the matcher costs 4.2 ms per pair,
linear), solving against the nearest own keyframe already processed instead of waiting for a nearer one.

**Memory.** The ray table is 98 MB of host memory; side B of a received keyframe stays on the GPU while the keyframe is kept (5 s
while its drone is searched, about 20 keyframes); an own side is built for every own keyframe while a drone is searched (61 kept).

**Tests.** `test/test_latency.py` (CPU: decoder, twin, sides, ray table, pose, matcher output, synthetic job), `test/test_graph.py` (event sharing).
Replays for latency: `test/play_pair.py --clock-file` (the nodes run on the system clock plus the player's offset, `RELLOC_CLOCK_FILE`,
instead of a 200-Hz /clock topic), `--stamp-log` (when each image set was published), `--ghost id=..,dump=..` (a recorded drone's
packets, written by a node with `RELLOC_TX_DUMP=file`, with its calibration and a heartbeat without locks: one live node beside the
VIO then sees the other drones without their work on the same board). Harness and results: relloc2 review24/latency.

## The 6-DoF output

The 4-DoF output takes the two VIO worlds to share gravity exactly, so its tilt error is the two VIOs' tilt disagreement. The solver
already estimates the relative roll and pitch in every solve (REFINE6). The 6-DoF output keeps them: lock = chordal mean of the lock
members' rotations, maintenance = geodesic 0.7 blend, withdraw test on the yaw difference (relloc2 round 23, `review23/o6maint`, variant
ship1_6y). relloc2's replays found lower error only while the VIOs disagree by more than REFINE6's own tilt error: e_1m lower by
0.6-1.1 cm (median) in the first 30 s after take-off on the June flights; no gain later in a flight, and none on TUM-VI or EuRoC.

With `RELLOC_6DOF=0` the lock, the maintenance and the withdrawals are relloc2's 4-DoF ones, and the 6-DoF estimate follows them as a
shadow. With `RELLOC_6DOF=1` the 6-DoF maintenance decides the withdrawals and the 4-DoF estimate is the shadow. A shadow skips a solve
that its own test would withdraw on (counted as `n_shadow_withdraw`). Both outputs therefore come from the same solves in every flight.

## Take-off and parallax floor

The sender triangulates its keypoints against its own past keyframes; a point gets a distance only when its views differ by at least a
parallax floor. The floor is 6 deg for every point: at take-off, in flight, and for the depth memory a hovering drone sends from
(`RELLOC_PARMIN_DEG`, since 24 Dec 2026). A keyframe becomes a camera's memory when at least 100 of its points have a distance, and a
memory depth never replaces a fresh one. Keyframes are processed from the first VIO pose and sent from the take-off latch (0.5 m above
the first pose), with no hold.

Earlier rules. Until 25 Oct 2026 the floor was 3 deg and the node waited 10 s after take-off. relloc2's review24 traced the early wrong
solves to the sender's hover map: in the hover after the climb no past keyframe has the 8-cm baseline, so every 3-D point the sender
sends comes from its depth memory, one stored keyframe from the end of the climb. At a 3-deg floor those points had a median parallax of
3.8-5.6 deg (13-15 deg in flight) and depth errors of 4.3-6.9 % (2.2-2.5 % in flight; `review24/early`). From 25 Oct to 24 Dec 2026 the
floor was 8 deg until 8 s after the latch and for the memory, 6 deg otherwise (rule PT8F6G8, `review24/fix` section 8).

The three rules on the encounters of relloc2's paper, with this package's lock rule (one solve decides alone): 3264 starts of two
June-flight drones with a 2-s horizon, and 9264 starts on TUM-VI, EuRoC and UZH-FPV in which the drones share a view, with a 5-s
horizon. The keyframe pairs and seeds are the same for all rules (relloc2 `explain` 8.64, 8.65):

| | drones: 3 deg | drones: 8, then 6 (before) | drones: 6 deg (now) | public: 3 deg | public: 8, then 6 (before) | public: 6 deg (now) |
|---|---|---|---|---|---|---|
| encounters localized | 99.7 % | 99.6 % | 99.6 % | 51.1 % | 47.8 % | 48.1 % |
| time to the first estimate, median / 90th pct | 0.61 / 0.84 s | 0.63 / 0.87 s | 0.63 / 0.84 s | 0.90 / 4.09 s | 0.92 / 4.00 s | 0.91 / 4.00 s |
| its error, median / 90th pct | 2.9 / 7.7 cm | 2.5 / 5.6 cm | 2.5 / 5.9 cm | 3.4 / 9.9 cm | 3.1 / 8.8 cm | 3.2 / 8.9 cm |
| wrong (more than 20 cm off) | 4 of 3253 | 0 of 3250 | 0 of 3250 | 76 of 4537 | 35 of 4225 | 44 of 4252 |

With one floor of 6 deg a drone has more points with a distance while it climbs: when both drones have just taken off, the first estimate
comes after 0.73 s instead of 0.84 s (median; 90th percentile 0.87 instead of 1.25 s, 60 starts). The price: on the public datasets 44
instead of 35 first estimates are wrong. The new ones are 20-31 cm off, and 14 of these 15 fall into the first 12 s of a recording. The
90th percentile of the error of our drones is 0.3 cm higher. In the live runs 8 instead of 2 transforms were withdrawn within 5 s of the
first one (`review24/paper/data/live_v6/withdraw_early.py`); the pair then searched again.

All drones of a flight should use the same value: a packet does not carry its sender's floor. Each node logs its own at the start
(`parallax_floor_deg`).

**One depth memory for the rig** (`RELLOC_MEM_SHARED=1`, the default since 8 Dec 2026). A hovering drone triangulates nothing new, so all
its 3-D points come from the memory. With one memory per camera a yaw in the hover drained it: each camera searched only its own store,
and after a turn it faces what another camera stored (nxt3's 4 Dec hover re-rendered for a turn: 689 memory depths at 0 deg, 358 at 90, 37
at 180; relloc2 `review24/hoveryaw_20261208`). Now a camera with fewer than 100 fresh points matches against the stored points of all four
cameras. The rest is unchanged: when and what a camera stores, the 1-deg cone around the bearing predicted from the camera's current pose,
the mutual nearest neighbour with cosine > 0.75, a stored point more than 0.3 m away, a fresh depth kept. Each stored point gives its
depth to one keypoint at most. On the same hover (relloc2 `review24/sharedmem_20261208`): 748 / 694 / 672 memory depths at 0 / 90 / 180
deg, none wrong (at least 379 at 180 deg without the matches that the rendering flatters). With nxt6 hovering 3.3 m away and both drones
turning, the receiver's solves are accepted at every turn (318-400 inliers, 176 needed); with one memory per camera they are rejected from
120 deg (133 / 43 / 8 inliers at 120 / 150 / 180 deg). The accuracy is the same (median 0.16 deg / 2.4 cm from the solve without a turn).
On the 4 Dec flight only the 15 hover keyframes change (5-13 % more memory depths). It costs about 5 ms per hover keyframe on an Orin NX
at 612 MHz (memory step 8.6 -> 13.6 ms; in flight the drones ran this step about 2.4x slower) and nothing in flight, where no camera is
short of fresh points; with every store full (1500 points per camera) 21.7 -> 50.6 ms. Limits: the turns are one hover moment re-rendered
by pure rotation (no real hover with a yaw has been recorded), and the memory still makes no new depth in a hover, so once the VIO's yaw
has drifted about 1 deg since the store its matches can be look-alikes. It changes only what a drone sends, so drones with either setting
can fly together. `RELLOC_MEM_SHARED=0` gives one memory per camera (the behaviour before 8 Dec 2026).

## The SOLO lock rule (RELLOC_SOLO, on by default)

Since 10 Dec 2026 the node searches with the SOLO rule (`core/c1.py` `SoloLock`; relloc2 `review24/explain/relloc_explained.txt`
7.38 D12 and D18): a solve locks the peer when it has a valid pose and its 6-DoF translation sigma `st6` is at most
2.5 mm + 1 mm x z, z = its RANSAC margin over the best pose more than 8 deg / 0.3 m away (`amb_8_03`). The same two numbers on every
rig, in place of the round-15 rule's per-rig consensus and solo tiers. Maintenance, the pair protocol and graph mode run as before.
Replays at 4 Hz on the same served solves (correct / wrong locks > 20 cm): our drones 6,463 / 0 against the round-15 rule's 6,517 / 1,
median lock time 0.37 s for both, p90 0.74 against 0.61 s; TUM-VI 4,681 / 5 against 4,595 / 10; EuRoC Machine Hall 5.0 against 11.5 %
wrong, Vicon room 2 0.74 against 5.6 %. `RELLOC_SOLO=0` restores the round-15 rule; `RELLOC_C1=1` overrides both.

Since 23 Dec 2026 this rule has no minimum of 30 inliers any more: `MININL` 8 in `core/orin_dump.py` (8 is what the fits need). The sigma
and the margin already refuse nearly every pose with fewer inliers. Replays of all recordings (encounters x 3 seeds, first accepted
estimate, wrong = more than 20 cm off; relloc2 explain 8.60-8.62):

| | no minimum | before (30) |
|---|---|---|
| our drones, 3,264 runs: located / wrong / median error | 99.6 % / 0 of 3,250 / 2.5 cm | 99.6 % / 0 of 3,250 / 2.5 cm |
| TUM-VI, EuRoC, UZH-FPV, 9,264 runs with a common view: located / wrong | 47.8 % / 35 of 4,225 | 47.7 % / 35 of 4,223 |
| the same: more than 1 m off | 8 | 8 |
| recordings of different places, 2,070 runs: accepted | 0 | 0 |

A solve still draws 375 RANSAC samples (`ITERS` 150: 150 from each direction and 75 from matches with 3-D on both sides). With fewer, the
rival pose is missed more often, so the margin comes out larger and the rule accepts more: 25 / 95 / 375 samples leave 90 / 43 / 35 wrong
estimates on the public datasets, and 95 would save only 2 ms per solve on the Orin (24.0 against 25.9 ms). `MININL=30` in the node's environment restores the
minimum. The round-15 rule (`RELLOC_SOLO=0`) and C1 keep the 30 they were evaluated with.

## The C1 lock rule (RELLOC_C1, off by default)

`RELLOC_C1=1` replaces the round-15 lock rule (`rule15.PeerLock`, as flown) by the rule chosen on 9-10 Dec 2026 (relloc2
`review24/explain/relloc_explained.txt` 7.38 D8 and D10; code `core/c1.py`). Maintenance, the pair protocol and graph mode run as
before. The rule has two halves, and whichever locks first wins:

- Single solves. A solve counts when it has a valid pose and the median matcher confidence of its final inliers is >= 0.35. SOLO: its
  6-DoF translation sigma is <= 2.5 mm + 1 mm x z. PAIR: an accepted solve on another own keyframe agrees within 2 deg / 14 cm, and both
  have sigma <= 8 mm and z >= 1. SEP: the same with sigma <= 15 mm, z >= 2, and own and received keyframes >= 0.3 s apart. z = the
  solve's margin over its best RANSAC hypothesis more than 8 deg / 0.3 m away.
- The pool. Every request against the peer adds its matches (each placed with its drone's VIO pose) and its candidate transforms (its
  pose, its 12 best RANSAC hypotheses, 8 distinct modes) to a pool of the last 5 s. At the first request, and then at every third request
  with >= 8 inliers, the pool is scored with a depth-aware count (a match supports a transform when it lands inside an ellipse: the
  solver's test angle across, a 5 % depth error along the direction a depth error moves it) and refitted. It locks when its margin over the
  best rival more than 8 deg / 0.3 m away is >= 6, its depth-aware sigma is <= 10 mm, its support spans >= 8 deg from each drone and
  >= 0.35 m, and at most 70 % of its support is "repeated".
- The repeated bit. Each drone marks the 3-D keypoints of a keyframe whose descriptor has a look-alike (cosine >= 0.78) >= 1 m away in
  this keyframe or its two previous ones, and sends the marks in one extra datagram per keyframe (camera id 0xFD; 62 B for 310 points).
  A row of the pool uses the sender's mark when it has the sender's 3-D point, else the own one. A mark that did not arrive counts as
  repeated. A node with this code and the flag off counts the datagram (`rx_peer` ... `bits`) and drops it; older code drops it as
  malformed (its length check). Turn the flag on on every drone at once.

Replays (relloc2 `review24/refit_check`; correct locks / wrong, 5 Hz and 4 Hz): our drones 6,511 / 1 and 6,518 / 0, EuRoC V1 2,251 / 6
and 2,147 / 8, TUM-VI 4,870 / 1 and 4,828 / 1, UZH-FPV 49 / 2 and 45 / 0. Against the flown rule at 4 Hz the drones' lock time p90 goes
from 0.610 to 0.772 s.

Port checks (relloc2 `review24/refit_check/port`, workstation, 10 Dec 2026):

- The node's lock (`c1.Lock`) on the replay's own served lists, all 78 tables (16,684 starts, 14,116 locks): every start identical (same
  locking request, same half, same time).
- Each piece against the replay's records: the single rule (1,396 starts), the pool (424 updates, every number), the repeated bit's
  comparison (152,995 keypoints), the solve's new outputs (margin, confidence median, candidates), and the pool rows the node builds itself.
- The repeated bit through the sender (fixed 10 Dec 2026; until then the sender marked EVERY 3-D keypoint repeated, so the pool half could
  never lock): the bit compares the descriptors a receiver decodes from the packet (`c1.unit_desc`), and the packet carries each
  keypoint's step as a one-byte code; the sender's float step had gone into the code's decoder, so every descriptor collapsed onto the
  PCA mean (pairwise cosine ~0.88 instead of ~0.4). Now, on the recorded sequences `senderseq_s3_nxt3` and `senderseq_tumvi_room2`
  (40 keyframes each), the sender's bits equal those of C1's bit formula (numpy float64) on what a receiver decodes from the sender's
  datagrams: 62,599 of 62,599 and 30,051 of 30,051 3-D keypoints. Share marked: 0.82 and 0.44 per keyframe (median); C1's bit files for
  the same drones: 0.84 (s3 nxt3) and 0.44 (TUM-VI room 2).
- `test/test_c1.py` (CPU): datagram, marks, placement, the rule's edges, the update schedule, a synthetic pooled lock, and the
  descriptors of the bit = a receiver's decode of the sender's codes.
- Two live nodes on the s3 recording (nxt3 + nxt6, 40 s at half speed; before the bit fix): both lock by PAIR 0.55 and 0.72 s after
  take-off, on the transforms of the flown rule (which locks after 0.29 and 0.45 s), no errors. With the flag off the code behaves as
  before (the tests above, sender bytes identical).

Cost on the workstation: about 1 ms more per solve (the C stage: margins and the pool's input), and a pool update every third request,
about 20 ms on the GPU with 4,000 pooled matches. The count runs as plain torch: a TorchScript version compiled for 20-90 s per new tensor
shape and held the receiver up for 33 s at its first update. Not measured on an Orin yet.

Logs: `lock` lines carry `lock_kind` (pair, sep, solo or pool); the start-up summary shows `lock_rule`. In graph mode a pool lock has
no member solves, so its edge goes out with an unknown sigma and inlier count, and other drones weight it neutrally. The C1 hooks change
`core/orin_dump.py` (now 361e416bdbcc), `core/node15.py` and `core/packet_codec.py`; with the flag off they do nothing.

## Layout

```
relloc_node.py        the node
live/                 new code: sender.py (relloc2's sender_lean.py as a class, with the parallax rule), receiver.py (node15.Node + the 6-DoF
                      estimate + nearest first), six.py, vio.py (pose at the image instant), calib.py (flight folder, calibration datagram), lens.py,
                      transport.py (between the drones: ROS 2 or UDP), pipe.py + cworker.py + pipe_cuda.py (the pipelined receiver),
                      xfeat_dla.py (XFeat's backbone on one or both DLA cores)
                      xfeat_proc.py (the image stage in its own process: RELLOC_XFEAT_PROC)
core/                 relloc2 modules, copies (md5 below): the evaluated receiver, lock rule, codec
                      + c1.py (new, 10 Dec 2026: the C1 lock rule, RELLOC_C1)
third_party/          XFeat + LighterGlue (verlab/accelerated_features e92685f, Apache-2.0: modules and weights unchanged)
config/relloc.env     the flags
scripts/              run_relloc.sh, build_xfeat_engine.py, mps.sh (the CUDA MPS server)
test/                 test_units.py, test_sender_parity.py, test_ros2_transport.py, test_nearest.py, play_pair.py (replay of recordings for the node),
                      test_xfeat_proc.py + fake_xfeat_helper.py (the helper process's protocol and failure handling with a stand-in helper, CPU only)
                      test_c1.py (the C1 lock rule, CPU only)
```

`core/` = relloc2's `orin_pkg/` (and `rule15.py`) of 2026-10-21, md5 (first 12 digits): `lg_trt.py` e28ac6ce6d5f, `lggraph.py`
0af5173cf243, `node15.py` 7a4f9339c890, `orin_dump.py` 9099bc2efefd, `packet_codec.py` 736ce588e7ef, `rig15.py` ac8fd1064250, `rule15.py`
75f995f0507a, `score_jit.py` 6440e24dae03, `solver.py` eca1e7c2ad9a, `xfeat_trt.py` 157675155eda, `data/desc_pca_tumvi.npz` 2e4d21ed009b,
`data/xfeat_b4_800x1280.onnx` 3c7e56cbba02. `data/desc_pca_tumvi.npz` is the PCA basis of the descriptors, `data/xfeat_b4_800x1280.onnx`
the XFeat backbone for TensorRT, `data/xfeat_b2_800x1280.onnx` (560bd6e8da35, new) the same backbone for two images (the DLA pair),
`data/xfeat_b4_int8.calib` (b44462c27a28, new) the INT8 scales of the DLA engines (TensorRT 10.3 entropy calibration on recorded drone
frames, the cache of relloc2 review24 GL A2; the batch-2 and batch-4 exports name their tensors alike). `data/xfeat_b2n_800x1280.onnx`
(d0da570848ea, new 1 Dec 2026) and `data/xfeat_b4n_800x1280.onnx` (9d7f9b071484, new) are the two graphs cut after the image
normalisation (ReduceMean + InstanceNormalization removed, input `img_norm`; every tensor after it keeps its name), and
`data/xfeat_b4n_int8.calib` (f4cb73c44513, new) is the calibration file plus one line, the scale of `img_norm` (that of the tensor it
replaces): the DLA engines are built from these (section "GPU sharing and the receiver"). The `.py` md5 values are those of the
copies of 2026-10-21: `node15.py`, `orin_dump.py`, `packet_codec.py` and `rule15.py` have changed here since (`git log` says when and why).

What the live code does differently from relloc2's evaluated replay:

- Features: XFeat runs on the four images in one batch (relloc2 ran one image per call): keypoint sets agree to Jaccard 0.998-0.999.
  The TensorRT backbone agrees with torch to Jaccard 0.986-0.991 (relloc2 measured 0.99).
- Attitude: gyro propagation with a gyro bias estimated online from consecutive VIO poses (relloc2 used the run's final bias); position
  interpolated linearly between two VIO poses (relloc2: cubic spline over the whole trajectory).
- Lens terms: applied to every ray, own and peer (relloc2 round 21 measured 0.3-0.7 cm higher error when a calibration with lens terms
  is read without them). The terms travel in the calibration datagram (new: 749 B, once per second, with a random session number; a
  receiver that sees the session change treats the peer as new, e.g. after a restart of its relloc).
- Times: a keyframe's time (packet header and own keyframes) is its image stamp + t_d, the instant on the IMU clock, which is the VIO's
  and the system's clock (relloc2 used the image log time). The gyro is integrated on the IMU payload stamps, as the VIO does (relloc2's
  replay used their log time). node15 maps a peer's header time to the own clock with the minimum of (arrival - header time) minus the
  minimum packet latency; that latency is the own sender's measured minimum (relloc2: 0.09 s fixed; live it includes the wait for the
  VIO pose, 60-75 ms in the replay).
- VIO epoch: the epoch in the packet headers and in the estimate messages is the one of the pose stream (+1 when it pauses for more than
  2 s or goes back in time); node15 counted its own resets.
- A solve that waited in the queue longer than 1 s is dropped (the replay's queue had no limit).
- Take-off: relloc2's replay solved from each drone's 0.5-m crossing with its ground keyframes as partners, as the latch does here; its
  floor changed at lift-off + 8 s, the node's until 24 Dec 2026 at the latch + 8 s (0.3-0.5 s later in the replays above).
- Rig: drones of the fleet only (four cameras, 1280 x 800, KB4). Peers of another rig are ignored.

## Tested

**2026-12-24 (one parallax floor of 6 deg; `live/sender.py`, `relloc_node.py`)**, on the Orin NX (GPU at 612 MHz, inside MPS, no VIO), logs
relloc2 `review24/paper/data/live_v6`:

- `test_units`, `test_c1`, `test_nearest`, `test_confirm`, `test_latency`, `test_graph`, `test_graph_merge`, `test_dump`, `test_xfeat_proc`: all
  pass, on the workstation and on the Orin.
- `test_sender_parity.py`: at sender_lean's settings the code before and after this change sends the same packets (8f6a3f1d79ed39fe). With
  `--rules` its four checks of the floor and of the depth memory pass.
- The pose computation alone (120 synthetic jobs, one core): 25.3 ms (median), as before.
- The same recordings through live nodes as on 23 Dec (6843e12: 8 deg until 8 s after the latch and for the memory, 6 deg otherwise), graded
  against motion capture:

| | this version | 6843e12 |
|---|---|---|
| first transform after both drones have taken off, three runs with three drones / two runs with two | 0.70-1.09 / 0.33-0.44 s | 1.37-2.07 / 1.11-1.14 s |
| share of the time with a transform, five runs | 97.1-99.0 % | 97.4-98.3 % |
| error of the transform in use, median / 90th percentile | 3.9 / 6.9 cm | 3.9 / 6.9 cm |
| the same: more than 10 cm / more than 20 cm off, share of the time | 1.3 / 0.02 % | 1.2 / 0.02 % |
| withdrawals, five runs | 39 | 28 (33 with ba516df on 15 and 16 Dec) |
| pose computation, three nodes on two cores each, median / 90th percentile | 38-39 / 86-89 ms | 37-39 / 88-94 ms |
| pose computation, two nodes, s3, median / 90th percentile | 29-31 / 46-69 ms | 29-31 / 48-63 ms |

  Eight of the 39 withdrawals came within 5 s after the first lock (2 of 28 before): the first lock now comes while the drones still climb.

**2026-12-23 (no minimum of 30 inliers; `core/orin_dump.py`)**, on the Orin NX (GPU at 612 MHz, inside MPS, no VIO), logs relloc2
`review24/paper/data/live_v5`:

- `test_units`, `test_c1`, `test_nearest`, `test_confirm`, `test_latency`, `test_graph`, `test_graph_merge`, `test_dump`, `test_xfeat_proc`: all
  pass, on the workstation and on the Orin.
- The pose computation alone (`live/pipe.py` `solve_c`, 120 synthetic jobs of 720-1,680 matches, one core): 25.4 ms (median) with and without
  the minimum; 6.1 ms for pairs without a common view, both ways.
- The same recordings through live nodes as on 15 and 16 Dec with ba516df (30 inliers), graded against motion capture:

| | this version | ba516df |
|---|---|---|
| share of the time with a transform, five runs | 97.4-98.3 % | 97.1-98.3 % |
| error of the transform in use, median / 90th percentile | 3.9 / 6.9 cm | 3.8 / 6.7 cm |
| the same: more than 10 cm / more than 20 cm off, share of the time | 1.2 / 0.02 % | 1.2 / 0.05 % |
| pose computation, three nodes on two cores each, median / 90th percentile | 37-39 / 88-94 ms | 37-38 / 82-89 ms |
| pose computation, two nodes, s3, median / 90th percentile | 29-31 / 48-63 ms | 28-30 / 54-76 ms |

  Updates after the first lock need at least 176 inliers, so the minimum never touched them.

**2026-11-30 (this version: MPS, DLA backbone, pipelined receiver, nearest first, 4 Hz)**, on the Orin NX (JetPack 6.2.1 / L4T R36.4.4,
TensorRT 10.3, torch 2.8.0, GPU at 612 MHz), relloc2 `review24/orinfinal` (logs raw/of1-of3):

- `build_xfeat_engine.py --dla`: 191 s per engine; on four recorded images its XFeat output (keypoints, scores, descriptors) is identical
  to that of the engine the DLA setup was measured with.
- `test/test_units.py`, `test/test_nearest.py` (8 checks): all pass. `test_sender_parity.py`: `RELLOC_TRI_PAD=0` gives the packets of the
  code before this version (same hash on the workstation); `TRI_PAD=80` does not (hence off by default).
- The pipelined receiver against `orin_dump.solve` (`RELLOC_PIPE_CHECK=1 RELLOC_NFLIGHT=1`, two nodes, s3 at half speed): 199 of 199
  solves identical in every field.
- Two nodes on ONE Orin (both senders, both receivers; nxt3 on cpus 2-4 with DLA core 0, nxt6 on 5-7 with DLA core 1; no VIO), s3
  simultaneous take-off in real time, inside an MPS server, graded against motion capture, against the behaviour before this version
  (serial receiver, every candidate at once, 5 Hz, XFeat on the GPU engine) in the same setting:

| | this version | before |
|---|---|---|
| first lock, s after the sender's lift-off (nxt3 <- nxt6, nxt6 <- nxt3) | 0.98, 0.92 | 1.03, 1.47 |
| wrong locks / withdrawals | 0 / 0 | 0 / 0 |
| held error 4-DoF, median / p90 | 3.9 / 7.4, 3.4 / 6.9 cm | 4.1 / 7.4, 3.8 / 6.5 cm |
| GPU busy, mean (worst 10 s) | 0.55 (0.59) | 0.73 (0.77) |
| keyframes skipped by a busy sender | 49 and 42 of 417 and 409 | 162 and 132 of 522 and 513 |
| sender, ms per keyframe (p50) | 256 | 240-246 |
| solve, ms from service start to result (p50) | 180-203 | 321-328 |
| solves dropped as stale (> 1 s queued) | 0 | 2-4 |

  Two senders and two receivers on one board are more than a drone runs; the sender's 256 ms there is above the 4-Hz period (250 ms),
  so it skipped one keyframe in eight. The gate checks (take-off latch, first sent keyframe, receiver, and the floor switch of that
  version) pass in every run.
- The backbone on both DLA cores (the pushed default since the second commit of 2026-11-30): XFeat's output identical to the single-core
  engine's on 160 of 160 images (40 image sets of both s3 recordings); the sender's time per keyframe (p50 / p90 ms, from the `prof`
  field):

| | backbone on DLA core 0 | on both DLA cores | backbone on the GPU (fp16) |
|---|---|---|---|
| one node alone: XFeat / whole keyframe | 112 / 201 (208) | 71 / 163 (170) | 56 / 143 (150) |
| one node beside the flight VIO: XFeat / whole keyframe | 120 / 228 (239) | 78 / 182 (198) | |
| keyframes skipped beside the VIO (185 s) | 4 of 737 | 4 of 737 | |
| GPU busy, one node beside the VIO (alone) | 0.429 (0.292) | 0.457 (0.315) | (0.392) |
| the VIO's hand-off p50 / p90 beside relloc (alone 14.17 / 15.53) | 14.77 / 16.58 | 14.97 / 16.42 ms | |

  The skipped keyframes all fall in the first second (the first keyframe takes 0.8-1.0 s: the triangulation graph is captured and the
  engines warm up), on the ground; none after it with the pair. Two nodes on one Orin (both nodes on both DLA cores, shared): first lock
  1.23 / 0.92 s after the sender's lift-off, 0 wrong locks, held 4.0 / 7.2 and 3.6 / 7.1 cm, gate 8 of 8, skipped 28 and 12 of ~410
  (single core per node: 49 and 42), GPU busy 0.62 (0.55).
- One drone's setup: the flight VIO (r41 build, GPU tracking, swarm-nxt's `OV_AFFINITY=0-7:4-7`, MPS client priority 0) on nxt3's s3
  recording, and one relloc node started by `run_relloc.sh` (cpus 4-7, nice 5, MPS priority 1, DLA engine; nxt3 only, so its receiver had
  no peer), in one MPS server, against the VIO alone: the VIO's image hand-off p50 / p90 / p99 14.17 / 15.53 / 24.81 ms alone, 14.74 /
  16.53 / 25.35 ms beside relloc (+0.6 / +1.0 / +0.5 ms; 5,529 image sets each); relloc's sender 229 / 240 ms per keyframe (p50 / p90), 7
  of 737 keyframes skipped; GPU busy 0.43 (the VIO alone ~0.13); cpus 4-7 22-25 % busy (9 % without relloc). No PX4 agent, planner or
  camera driver ran (they run on the drone): the drone test is the check that counts.

This version (ROS 2 between the drones), 2026-10-30, on the workstation (RTX 5070, ROS 2 Humble, Fast DDS 2.6.11; relloc2
`review24/ros2tx`). The sender and core/ are unchanged.

- `test/test_units.py`: all pass. `test/test_sender_parity.py ... 216e2fed6c33b515 --rules`: sender_lean's packets, every rule check passes.
- `test/test_ros2_transport.py` (new; 34 checks pass): two transports in one process, in both domain modes and with both receive loops.
  Discovery; 760 datagrams each way (20 bursts of 36 plus calibration and estimate datagrams, one side sending from two threads) arrive
  byte for byte and in order; the counters agree; no own datagram; a message with another layout is deserialized; clean close.
- Transport benchmark, two processes over loopback with Fast DDS on UDP only, 40 s per run, 2 runs per cell: every datagram arrived
  (7,998 of 7,998). Back-to-back bursts: keyframe complete after 0.79-0.82 ms against 0.25 ms for raw UDP, receive CPU 0.82-0.88 against
  0.30 ms per keyframe. Datagrams spaced as at 24 Mbit/s: 0.035 against 0.01 ms per datagram, receive CPU 2.06-2.17 against 0.66-0.71
  ms per keyframe. The first version of the receive loop (an executor) took 6.4-6.9 ms per keyframe spaced, 1.2-1.3 ms in bursts.
- Replays through two nodes of this version, as in the test below (three scenarios, every camera frame at half speed, graded against
  motion capture), raw UDP and ROS 2 (`RELLOC_ROS_DOMAIN` set) interleaved, one run each, plus one ROS 2 run with the datagram topics in
  the nodes' own domain (`RELLOC_ROS_DOMAIN` empty). Both nodes ran on one host, where Fast DDS used shared memory between them (each
  ROS 2 node mapped 4 more Fast DDS segments), so the latency and CPU below are not the radio's:

| scenario (per direction: nxt3 <- nxt6, nxt6 <- nxt3) | transport | first lock after the later lift-off: error | wrong locks / withdrawals | held error, median / 90th pct |
|---|---|---|---|---|
| s3, simultaneous take-off | UDP | 1.00 s: 2.8 cm, 1.00 s: 1.4 cm | 0 / 0 | 3.8 / 6.7, 3.4 / 7.1 cm |
| | ROS 2, domain of its own | 1.00 s: 2.8 cm, 1.00 s: 1.4 cm | 0 / 0 | 3.7 / 6.8, 3.6 / 7.0 cm |
| | ROS 2, the nodes' domain | 1.00 s: 1.3 cm, 0.77 s: 4.7 cm | 0 / 0 | 3.9 / 6.9, 3.7 / 6.9 cm |
| s3, nxt6 takes off 30 s after nxt3 | UDP | 0.40 s: 5.6 cm, 0.37 s: 3.5 cm | 0 / 0 | 3.9 / 7.4, 3.8 / 7.0 cm |
| | ROS 2, domain of its own | 0.40 s: 5.6 cm, 0.37 s: 3.5 cm | 0 / 0 | 3.8 / 7.0, 3.8 / 7.3 cm |
| s1, nxt6 takes off 25 s after nxt3 | UDP | 0.30 s: 6.6 cm, 0.41 s: 7.9 cm | 0 / 0 | 4.5 / 7.9, 5.0 / 8.8 cm |
| | ROS 2, domain of its own | 0.30 s: 5.6 cm, 0.15 s: 4.8 cm | 0 / 0 | 4.2 / 7.0, 4.9 / 8.3 cm |

- Datagrams: in every run and direction the receiver got every keyframe datagram the sender sent (6,660-22,320 per direction), all in
  time (no late, duplicate, stale or bad datagram), and every datagram but at most the last one sent at the stop. No queue drop, no
  publish or receive error over ROS 2; one UDP calibration datagram failed in the first 5 s, sent before the peer's port was bound.
- Header latency (the receiver's arrival of a keyframe's first header datagram minus the sender's send, on the shared sim clock): mean
  0.6-1.2 ms later over ROS 2 than over UDP (wall-clock equivalent; the clock steps by 5 ms, about 470 headers per direction). The DDS
  part was 0.03-0.05 ms (median); the receive thread took the datagrams 0.21-0.27 ms after their reception (median; the 90th percentile
  of the last 2,000 datagrams reached 3.7 ms once).
- CPU, at half speed: the node processes took 21-29 % of one core with either transport (ROS 2 minus UDP, same scenario and node: 0.0
  to +2.4 points); the receive thread 0.18-0.23 % (ROS 2) against 0.06-0.12 % (UDP).
- In both s3 scenarios UDP and ROS 2 (domain of its own) first locked on the same keyframe pairs with the same estimate. In s1 the
  nxt6 <- nxt3 lock came at 0.15 s over ROS 2 and 0.41 s over UDP; two earlier UDP runs of this direction locked at 0.18 and 0.31 s
  (review24/clock and the runs below), so one run per arm does not separate the transports. One accepted maintenance solve of the run
  in the nodes' domain was 20.2 cm off; it caused no withdrawal.

The version with the take-off latch and PT8F6G8 (the rule before 24 Dec 2026), 2026-10-25, on the workstation (RTX 5070, ROS 2 Humble; relloc2 `review24/branch`):

- `test/test_sender_parity.py`: at sender_lean's settings the sender still builds sender_lean's packets (216e2fed6c33b515). With
  `--rules`, on the same 40 keyframes: a switch from 8 to 6 deg at the middle keyframe gives every keyframe the fresh 3-D points of a
  fixed 8-deg floor before it and of a fixed 6-deg floor from it on (40 of 40); the 8-deg points are a subset of the 3-deg ones; with
  the depth memory forced on, each of the 16 stores holds exactly its keyframe's points at >= 8 deg (the gate removed points from 12 of
  them), and no keypoint has two 3-D points (2,466 do without the memory fix).
- `test/test_units.py`: all pass.
- Replays through two nodes of that version with their defaults, from each drone's first VIO pose on the ground (`test/play_pair.py`,
  and relloc2's copy of it that plays one drone late, `review24/deploy/e2e/scripts/play_shift.py`), as in the first test below but with relloc2's current inputs (the VIO of a4b4f19 and its
  flight folders, lens terms), every camera frame at half speed. Per drone the node processed its 26-52 keyframes before the latch (on
  the ground and below 0.5 m) without sending them; the first keyframe sent was the first above 0.5 m (at 0.55-0.70 m, 0.3-0.5 s after
  lift-off: the drones climb at 1.0-1.4 m/s, 0.20-0.28 m per keyframe); no solve used an own keyframe from before it, and the peer
  received no older header; the floor changed from 8 to 6 deg at the keyframe 8 s after the latch. Graded against motion capture (error
  = where the receiver places the peer's IMU):

| scenario (per direction) | first lock after the later drone's lift-off: error | wrong locks / withdrawals | held error, median / 90th pct |
|---|---|---|---|
| s3, simultaneous take-off | 1.1 s: 2.1 cm, 0.9 s: 3.2 cm | 0 / 0 | 3.7-3.9 / 7.2-7.4 cm |
| s3, nxt6 takes off 30 s after nxt3 | 0.4 s: 5.5 cm, 0.5 s: 5.2 cm | 0 / 0 | 3.6-3.9 / 6.7-7.0 cm |
| s1, nxt6 takes off 25 s after nxt3 (the late sender of relloc2's early wrong locks) | 0.3 s: 5.9 cm, 0.3 s: 5.8 cm | 0 / 0 | 4.1-4.9 / 7.4-9.0 cm |

The first version on the same three scenarios locked 10.1-10.3 s after the later lift-off, 0.8-14.7 cm off. Of the 436 accepted solves,
2 were more than 20 cm off, neither usable by the lock rule. One run per scenario and 7-9 solves in a sender's first 8 s: the runs show
that the node applies the rule as intended; the per-solve effect comes from relloc2's replay (section "Take-off and parallax floor").

The first version (10-s hold, floor 3 deg), 2026-10-22, on the workstation (RTX 5070, ROS 2 Humble; not rerun with this version):

- `test/test_sender_parity.py`: the sender class builds the same packets as relloc2's `sender_lean.py`, byte for byte, on its sequence
  file (40 keyframes of nxt3, 23 June; SHA-256 216e2fed6c33b515).
- `test/test_units.py`: 6-DoF composition = the direct 6-DoF transform (1e-15); at zero tilt the 6-DoF lock and maintenance equal the
  4-DoF ones; rays with lens terms = relloc2 round 21 (`md21.py`) bit for bit on 20,000 pixels; calibration datagram round trip; the
  node's epoch follows the header epoch.
- An independent review of the new code before the final runs found two faults, both fixed: the epoch of the estimate messages could
  differ from the packet headers' after a VIO restart (the peer then drops every estimate message and nothing is ever confirmed), and a
  restarted peer process was not recognised (now: session number in the calibration datagram).
- Replay: two drones of 23 June (s3: nxt3 and nxt6) through two nodes on one workstation, UDP on localhost, ROS 2 sim time
  (`test/play_pair.py`: the recorded images at 30 Hz, the recorded PX4 IMU, the VIO trajectories of relloc2's registry as `/poseimu`;
  relloc2's calibrations of these flights, without lens terms). Graded offline against motion capture with relloc2's physical mounts
  (e_t: where the receiver places the peer's IMU in its current VIO frame against where it is):

| 23 June, s3, 160 s of sending per drone (nxt3 <- nxt6 / nxt6 <- nxt3) | 4-DoF primary, torch XFeat | 6-DoF primary, TensorRT XFeat |
|---|---|---|
| first lock after the drone's first packet | 0.33 / 0.47 s | 0.31 / 0.42 s |
| withdrawals (each followed by a re-lock) | 0 / 1 | 0 / 2 |
| share of the locked time with status `confirmed` | 100 / 99.9 % | 100 / 98.4 % |
| e_t, median / 90th percentile | 3.3 / 6.5 cm, 3.5 / 7.9 cm | 3.3 / 6.9 cm, 3.4 / 7.0 cm |
| e_1m (= e_t + 1 m x rotation error), median, 4-DoF / 6-DoF output | 4.1 / 4.1 cm, 4.3 / 4.3 cm | 4.2 / 4.1 cm, 4.2 / 4.1 cm |
| tilt error, median, 4-DoF / 6-DoF, first 30 s of sending (10-40 s after take-off) | 0.59 / 0.38 deg, 0.57 / 0.40 deg | 0.61 / 0.41 deg, 0.61 / 0.44 deg |
| e_1m, median, 4-DoF / 6-DoF, same 30 s | 4.6 / 4.2 cm, 5.5 / 5.2 cm | 4.2 / 3.8 cm, 4.7 / 4.3 cm |
| tilt error, median, 4-DoF / 6-DoF, after 60 s of sending | 0.34 / 0.39 deg, 0.32 / 0.37 deg | 0.35 / 0.41 deg, 0.35 / 0.38 deg |
| e_t > 20 cm, share of graded headers | 0.4 / 0.0 % | 0.0 / 1.7 % |
| keyframes sent (5 Hz = 800) | 712 / 732 | 714 / 730 |
| sender per keyframe, median / 90th pct (decode + XFeat + triangulation + packet) | 69-71 / 86-89 ms | 63-66 / 80-84 ms |
| wait for the VIO pose after the image, median | 74-79 ms | 73-78 ms |
| solve, median / 90th pct (two nodes share one GPU) | 72-74 / 118-121 ms | 72-73 / 112-114 ms |

Both runs replay every camera frame (30 Hz); 89-91 % of the 5-Hz keyframes went out, the others lacked one of the four images at the
node (localhost DDS dropped 6-16 % of the 0.2-0.4-MB best-effort image messages). Graded: every received peer header while locked, 708-729
per direction. The 6-DoF output is better in the first 30 s of sending (tilt 0.16-0.21 deg lower, e_1m 0.3-0.4 cm lower) and slightly
worse after 60 s (tilt 0.03-0.06 deg higher), as in relloc2 round 23. One run per setting: the differences between the two columns
(engine, primary output) are within run-to-run scatter and do not compare the two settings. Per solve (at the solve's own keyframes, 4-DoF
primary run, 112-118 solves per direction) the tilt error is 0.36-0.37 deg for the 4-DoF value and 0.26-0.29 deg for the 6-DoF one.

Not tested: on the Orin; over a radio link; with the live VIO (the replay feeds recorded VIO trajectories); with three or more drones; on
recordings made after 15 Oct (capture stamps, calibrations with lens terms); a VIO restart in flight; a landing and a second take-off
without a restart of relloc.

## Limits

- Compute on the Orin: see "Tested" (2026-11-30). A sender slower than the keyframe period skips keyframes (census: `kf_dropped_busy`,
  `sender_ms_med`); check both on the drone. Not in this version (measured in relloc2's harness, not ported): CUDA graphs for the
  receiver's peer side and matcher host work and for the sender's remaining eager steps, and the sender in a process of its own; they cut
  GPU busy and the sender's time further.
- The node has run beside the flight VIO on the Orin only as described in "Tested", not on a drone with PX4 and the rest of the flight
  stack (see "GPU sharing and the receiver", CPUs). Compare the VIO alone with the VIO beside relloc before a flight relies on it.
- The packet header carries the peer's pose at its keyframe; `position` is therefore 0.1-0.3 s old.
- ROS 2 between the drones has run on one workstation only: not over the drones' Wi-Fi, not on the Orin (its receive CPU above is an
  estimate), not through domain_bridge, not with three or more drones. Measure it on the drones' Wi-Fi before a flight relies on it.
- No time synchronisation is needed between drones (each receiver estimates the clock offset from the packet headers), but the camera
  stamps, the VIO stamps and the IMU stamps of one drone must share its clock, as the VIO requires anyway.

## Replaying recordings

One node per drone, each with its own `RELLOC_ID`, flight folder and the player's topics, then the player:

```bash
export ROS_DOMAIN_ID=87 RELLOC_SIM_TIME=1 RELLOC=1 RELLOC_TRANSPORT=ros2 RELLOC_ROS_DOMAIN=88   # a domain nobody else uses on this host
RELLOC_ID=3 RELLOC_FLIGHT_DIR=<folder nxt3> RELLOC_TOPIC=nxt3/relloc \
  RELLOC_CAM_TOPICS=/nxt3/cam0/compressed,/nxt3/cam1/compressed,/nxt3/cam2/compressed,/nxt3/cam3/compressed \
  RELLOC_POSE_TOPIC=/nxt3/poseimu RELLOC_IMU_TOPIC=/nxt3/fmu/out/sensor_combined bash relloc/scripts/run_relloc.sh &
# ... the same for nxt6 (RELLOC_ID=6, /nxt6/...)
python3 relloc/test/play_pair.py --all-frames --drone ns=nxt3,mcap=<cams.mcap>,traj=<vio.tum>,bag=<bag.mcap>,toff=<t_d> --drone ns=nxt6,...
```

With `RELLOC_ROS_DOMAIN` empty the datagram topics share the player's domain, which both nodes are in. With `RELLOC_TRANSPORT=udp` give
each node its ports: `RELLOC_PORT=47803 RELLOC_DEST=127.0.0.1:47806` for nxt3, swapped for nxt6. On one host Fast DDS may carry the
datagrams through shared memory, so latency and CPU there are not the radio's.

`traj` is the estimator's trajectory in camera time (`toff` = its t_d shifts it to the IMU time of `/poseimu`). For recordings made
before 15 Oct (arrival stamps) pass `--imu-stamp log`, which reproduces how relloc2 aligned the gyro with those recordings.
