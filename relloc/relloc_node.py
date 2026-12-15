#!/usr/bin/env python3
"""relloc live node: cross-drone relative localization (relloc2 "General Route") on one drone, beside its VIO.

What it does, per drone (one process; the three main threads, and with the fast setting (RELLOC_FAST, on by default) a prep and an intake
thread, README "Latency"):
  sender     every 0.2 s: the four images of one instant + the VIO pose at that instant -> XFeat (3000 keypoints per image) -> rays
             (KB4 + lens terms) -> triangulation against the drone's own past keyframes -> v3 packet (about 43 kB in 36 datagrams) -> transport.
             Every keyframe from the first VIO pose is processed (the first keyframes sent have triangulation partners from the ground
             and the start of the climb); packets leave, and own keyframes enter the receiver, from the take-off latch (VIO 0.5 m above
             its first pose) on.
             Parallax floor 8 deg until the latch + 8 s, then 6 deg (relloc2 review24 rule PT8F6G8, live/sender.py)
  receiver   the other drones' datagrams -> node15 (decode, pairing with own keyframes, solve on the GPU, lock rule, maintenance, pair
             protocol) -> per peer the transform of the peer's VIO world into the own VIO world, 4-DoF and 6-DoF
  transport  datagram intake: ROS 2 (RELLOC_TRANSPORT=ros2, one best-effort message per datagram on /relloc/dg/d<id>) or UDP
             (RELLOC_TRANSPORT=udp, RELLOC_DEST), live/transport.py
Inputs: the camera topics of the VIO (CompressedImage or Image), the VIO pose (run_online_msckf's /poseimu), the PX4 IMU (gyro between
        VIO poses), the flight folder.
Outputs (prefix RELLOC_TOPIC, default relloc):
  <prefix>/peer<id>/transform        geometry_msgs/TransformStamped, global <- peer<id>/global: the primary output (RELLOC_6DOF selects it)
  <prefix>/peer<id>/transform_4dof   the 4-DoF output (rotation about gravity only)
  <prefix>/peer<id>/transform_6dof   the 6-DoF output (full rotation)
  <prefix>/peer<id>/position         geometry_msgs/PointStamped: the peer's last header position mapped by the primary output
  <prefix>/status                    std_msgs/String, JSON, 1 Hz: per peer status (searching / provisional / confirmed / adopted), counts
  Transforms are published only while the own lock holds (status provisional or confirmed); 'confirmed' = the peer's own independent
  estimate agrees (20 cm / 2 deg). A consumer should act on confirmed only (DEPLOY_CONFIG of relloc2).
  Graph mode (RELLOC_GRAPH=1, the default since 4 Dec 2026; README "Graph mode"): transforms for every drone in the graph (own lock, adopted, chained); no pair
  protocol, so the per-peer status stays provisional: the status JSON's graph.peers.<k>.checked (every edge on the path checked by
  continuous two-way agreement through the heartbeats, within RELLOC_CONFIRM_CM / _DEG, re-checked at least once a second, or by a passed
  triangle) takes the place of confirmed, and
  since 4 Dec 2026 transform_confirmed carries the graph's transform while it is checked (at once and at 5 Hz).
  Merge mode (RELLOC_GRAPH_MERGE=1, the default since 15 Dec 2026; 0 = the paths and the loop test above; README "Merge mode"): the graph's
  transforms come from all live locks at once (age-weighted fit, a lock beyond RELLOC_GRAPH_MERGE_CM / _DEG of it left out); no loop test;
  checked / transform_confirmed = the drone is tied by two routes that share no lock, made of locks within RELLOC_GRAPH_MERGE_CONFIRM_CM /
  _DEG of the fit (default half of RELLOC_CONFIRM_CM / _DEG).
  RELLOC_LOG_DIR/relloc_<id>_<time>.jsonl: every own keyframe, received header, solve, lock, withdraw and output change (for grading).
Settings: environment variables, see config/relloc.env and README.md. `python3 relloc_node.py --check` prints them and exits."""
import os, sys, json, time, threading, collections, signal, math, random
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')   # before numpy: the receiver's numerics
import numpy as np                                                                                       # otherwise take every core
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live import paths, calib as CAL, vio as VIO, transport as TR
E = os.environ.get


def _id_default():
    import re, socket
    m = re.findall(r'\d+', socket.gethostname()); return m[-1] if m else ''


FAST_SET = (('RELLOC_C_WARM', '6'), ('RELLOC_EVENT_SHARE', '1'), ('RELLOC_POSE_LATE', '1'), ('RELLOC_PREP', '1'), ('RELLOC_FAST_SIDE', '1'), ('RELLOC_RAY_LUT', '1'),
            ('RELLOC_OWN_EARLY', '1'), ('LG_FAST_OUT', '1'), ('RELLOC_FAST_DEC', '1'), ('RELLOC_IMU_RAW', '1'), ('RELLOC_INTAKE', '1'), ('RELLOC_EVENT_LOOP', '1'))
def fast_on():
    """RELLOC_FAST: the low-latency settings as one switch. ON BY DEFAULT since 2 Dec 2026 (unset or empty = on); RELLOC_FAST=0 turns the
    whole set off (the node then works in the order it had up to 5ecf991)."""
    return (os.environ.get('RELLOC_FAST') or '1').strip() != '0'


def fast_defaults():
    """RELLOC_FAST (on by default, see fast_on): the low-latency settings of relloc2 review24/latency in one switch (README "Latency"). They
    move work in time or build the same numbers another way (the built numbers are compared value for value on the Orin by the *_CHECK
    switches). Two of them change WHEN something is computed in a way a number can see: RELLOC_POSE_LATE asks for the keyframe's VIO pose
    after XFeat (the answer is made independent of the asking time: vio.VioBuffer bias_at_pose) and RELLOC_C_WARM makes the first solves
    use the scoring kernel every later solve uses. Each can still be set on its own (e.g. RELLOC_INTAKE=0). Called before the settings
    are read and before the modules that read theirs at import."""
    if fast_on():
        for k, v in FAST_SET: os.environ.setdefault(k, v)


def config():
    fast_defaults()
    c = {'id': E('RELLOC_ID', '') or _id_default(), 'flight_dir': E('RELLOC_FLIGHT_DIR', ''), 'pose': E('RELLOC_POSE_TOPIC', '/poseimu'),
         'pose_type': E('RELLOC_POSE_MSG_TYPE', 'geometry_msgs/msg/PoseWithCovarianceStamped'), 'imu': E('RELLOC_IMU_TOPIC'), 'imu_type': E('RELLOC_IMU_MSG_TYPE'),
         'cams': E('RELLOC_CAM_TOPICS', ''), 'cam_type': E('RELLOC_CAM_MSG_TYPE', ''), 'port': int(E('RELLOC_PORT', '47800')),
         'dest': E('RELLOC_DEST', '255.255.255.255:47800'), 'six': E('RELLOC_6DOF', '0') == '1', 'hold': float(E('RELLOC_TAKEOFF_HOLD_S', '0')),
         'dz': float(E('RELLOC_TAKEOFF_DZ', '0.5')), 'log_dir': os.path.expanduser(E('RELLOC_LOG_DIR', '~/relloc_logs')), 'td': E('RELLOC_TD_S', ''),
         'peers': E('RELLOC_PEERS', ''), 'max_queue_s': float(E('RELLOC_MAX_QUEUE_S', '1.0')), 'topic': E('RELLOC_TOPIC', 'relloc').strip('/'),
         'sim_time': E('RELLOC_SIM_TIME', '0') == '1', 'prio': E('RELLOC_SENDER_PRIO', '1') == '1', 'name': E('RELLOC_NODE_NAME', ''),
         'engine': E('RELLOC_XFEAT_ENGINE', 'auto'), 'parmin': float(E('RELLOC_PARMIN_DEG', '6')), 'parmin_early': float(E('RELLOC_PARMIN_EARLY_DEG', '8')),
         'early_s': float(E('RELLOC_PARMIN_EARLY_S', '8')), 'mem_gate': float(E('RELLOC_MEM_GATE_DEG', '8')),
         'c1': E('RELLOC_C1', '0') == '1',   # 2026-12-10: the C1 lock rule (core/c1.py; explain 7.38 D8 / D10): OFF by default
         'solo': E('RELLOC_SOLO', '1') == '1' and E('RELLOC_C1', '0') != '1',   # 2026-12-10: the SOLO rule (core/c1.py SoloLock; explain 7.38 D18), the default when C1 is off; 0 = the round-15 rule of rule15.py, as flown before
         'mem_shared': E('RELLOC_MEM_SHARED', '1') == '1',   # one depth memory for the rig (live/sender.py depth_memory_shared): ON by default since 8 Dec 2026; 0 = one per camera, as before
         'transport': E('RELLOC_TRANSPORT', 'ros2').strip().lower(), 'ros_domain': E('RELLOC_ROS_DOMAIN', '100').strip(), 'ros_depth': E('RELLOC_ROS_DEPTH', '128').strip(),
         'kf_hz': float(E('RELLOC_KF_HZ', '4')), 'pipe': E('RELLOC_PIPELINE', '1') == '1', 'nflight': int(E('RELLOC_NFLIGHT', '3')), 'cproc': E('RELLOC_C_PROC', '1') == '1',
         'rx_sprio': int(E('RELLOC_RX_STREAM_PRIO', '-1')), 'nearest': E('RELLOC_NEAREST_FIRST', '1') == '1', 'near_inl': int(E('RELLOC_NEAREST_MIN_INL', '8')),
         'sched_block': E('RELLOC_SCHED_BLOCK', '1') == '1', 'tri_pad': int(E('RELLOC_TRI_PAD', '0')),
         # the shared-lock graph (README "Graph mode"); ON by default since 4 Dec 2026 (RELLOC_GRAPH=0 = pair mode, the default before)
         'c_warm': int(E('RELLOC_C_WARM', '0')), 'event': E('RELLOC_EVENT_SHARE', '0') == '1', 'pose_late': E('RELLOC_POSE_LATE', '0') == '1', 'tx_dump': E('RELLOC_TX_DUMP', ''), 'rx_dump': E('RELLOC_RX_DUMP', ''), 'ray_lut': E('RELLOC_RAY_LUT', '0') == '1', 'fast_side': E('RELLOC_FAST_SIDE', '0') == '1', 'fast_side_check': E('RELLOC_FAST_SIDE_CHECK', '0') == '1', 'own_early': E('RELLOC_OWN_EARLY', '0') == '1', 'event_loop': E('RELLOC_EVENT_LOOP', '0') == '1', 'intake': E('RELLOC_INTAKE', '0') == '1', 'imu_raw': E('RELLOC_IMU_RAW', '0') == '1', 'clock_file': E('RELLOC_CLOCK_FILE', ''), 'ray_lut_check': E('RELLOC_RAY_LUT_CHECK', '0') == '1', 'prep': E('RELLOC_PREP', '0') == '1',
         'graph': E('RELLOC_GRAPH', '1') == '1', 'g_rank': E('RELLOC_GRAPH_RANK', 'auto').strip().lower(), 'g_path': E('RELLOC_GRAPH_PATH', 'sum_chk').strip().lower(),
         'g_drop': E('RELLOC_GRAPH_DROP', 'q').strip().lower(),   # the edge a failed loop drops: q = yaw sigma / sqrt(inliers), checked counts half; sigma = the rule up to 23dc835
         # merge mode (15 Dec 2026; relloc2 explain 8.47-8.54; README "Merge mode"): ON by default since 15 Dec 2026 (0 = paths + loop test, as before).
         # 1 = the graph's transforms from ALL live locks at once
         # (age-weighted least squares), a lock farther than _CM / _DEG from the fit left out (0 = that limit off), no loop test, checked = two routes
         'g_merge': E('RELLOC_GRAPH_MERGE', '1') == '1',   # its other settings are read below, only when it is on (with it off nothing new is read or checked)
         # accuracy (review24/graphlock/limits, 3 Dec 2026): pair-mode confirmation limit and mode, the fused confirmed output, the maintenance
         # blending weight and withdrawal limit (the rule up to dc17349: RELLOC_CONFIRM_CM 20, _DEG 2, _MODE once, _FUSE 0, RELLOC_MAINT_WEIGHT 0.7, RELLOC_WITHDRAW_CM 20, _DEG 2)
         'conf_cm': float(E('RELLOC_CONFIRM_CM', '7')), 'conf_deg': float(E('RELLOC_CONFIRM_DEG', '1')),
         'conf_mode': E('RELLOC_CONFIRM_MODE', 'continuous').strip().lower(), 'conf_fuse': E('RELLOC_CONFIRM_FUSE', '1') == '1',
         'maint_w': float(E('RELLOC_MAINT_WEIGHT', '0.5')), 'wd_cm': float(E('RELLOC_WITHDRAW_CM', '10')), 'wd_deg': float(E('RELLOC_WITHDRAW_DEG', '1')),
         'g_loop_cm': float(E('RELLOC_GRAPH_LOOP_CM', '20')), 'g_loop_deg': float(E('RELLOC_GRAPH_LOOP_DEG', '2')), 'g_hyst_db': float(E('RELLOC_GRAPH_HYST_DB', '3')),
         'g_thr_dbm': E('RELLOC_GRAPH_THR_DBM', '-80').strip(), 'g_ttl': float(E('RELLOC_GRAPH_TTL_S', '10')), 'g_top': int(E('RELLOC_GRAPH_TOP', '4')),
         'g_search': int(E('RELLOC_GRAPH_SEARCH', '2')), 'g_update': int(E('RELLOC_GRAPH_UPDATE', '2')), 'hb_hz': float(E('RELLOC_HB_HZ', '10')),
         'radio_if': E('RELLOC_RADIO_IF', '').strip(), 'local_lo': E('RELLOC_LOCAL_LOCALHOST', '0') == '1'}
    if not c['id'] or not c['id'].isdigit() or not 0 <= int(c['id']) <= 255: raise SystemExit(f'RELLOC_ID must be a drone number 0-255 (hostname gives {_id_default()!r})')
    c['id'] = int(c['id'])
    if c['transport'] not in ('ros2', 'udp'): raise SystemExit(f"RELLOC_TRANSPORT {c['transport']!r}: ros2 or udp")
    if c['ros_domain'] and (not c['ros_domain'].isdigit() or not 0 <= int(c['ros_domain']) <= 232):
        raise SystemExit(f"RELLOC_ROS_DOMAIN {c['ros_domain']!r}: a ROS domain id (0-101 on Linux), or empty for the node's own domain")
    c['ros_domain'] = int(c['ros_domain']) if c['ros_domain'] else None
    if not c['ros_depth'].isdigit() or int(c['ros_depth']) < 1: raise SystemExit(f"RELLOC_ROS_DEPTH {c['ros_depth']!r}: history depth per topic, >= 1")
    c['ros_depth'] = int(c['ros_depth'])
    for k, v in (('parmin', 'RELLOC_PARMIN_DEG'), ('parmin_early', 'RELLOC_PARMIN_EARLY_DEG'), ('mem_gate', 'RELLOC_MEM_GATE_DEG')):
        if not 0 <= c[k] < 90: raise SystemExit(f'{v} {c[k]}: a parallax angle in deg, 0-90')
    if c['early_s'] < 0 or c['hold'] < 0: raise SystemExit('RELLOC_PARMIN_EARLY_S and RELLOC_TAKEOFF_HOLD_S: seconds, >= 0')
    if not c['flight_dir']: raise SystemExit('RELLOC_FLIGHT_DIR: the flight folder of this drone (deploy_vio.py output) is required')
    if not 0.5 <= c['kf_hz'] <= 10: raise SystemExit(f"RELLOC_KF_HZ {c['kf_hz']}: keyframes per second, 0.5-10")
    if c['graph']:
        if c['transport'] != 'ros2': raise SystemExit('RELLOC_GRAPH=1 needs RELLOC_TRANSPORT=ros2 (a keyframe subscription is the request)')
        if c['g_rank'] not in ('auto', 'id', 'rssi'): raise SystemExit(f"RELLOC_GRAPH_RANK {c['g_rank']!r}: auto, id or rssi")
        if c['g_path'] not in ('sum_chk', 'sum', 'hops', 'conf'): raise SystemExit(f"RELLOC_GRAPH_PATH {c['g_path']!r}: sum_chk, sum, hops or conf")
        if c['g_drop'] not in ('q', 'sigma'): raise SystemExit(f"RELLOC_GRAPH_DROP {c['g_drop']!r}: q or sigma")
        if not (0 < c['g_loop_cm'] <= 200 and 0 < c['g_loop_deg'] <= 30 and c['g_hyst_db'] >= 0 and c['g_ttl'] > 0 and 1 <= c['hb_hz'] <= 50):
            raise SystemExit('RELLOC_GRAPH_LOOP_CM / _LOOP_DEG / _HYST_DB / _TTL_S / RELLOC_HB_HZ out of range')
        if c['g_top'] < 1 or c['g_search'] < 0 or c['g_update'] < 0: raise SystemExit('RELLOC_GRAPH_TOP >= 1, RELLOC_GRAPH_SEARCH / _UPDATE >= 0')
        if c['g_merge']:   # _LOG_S: output_graph log lines per peer at least this far apart (0 = every fit)
            try: c.update(g_merge_cm=float(E('RELLOC_GRAPH_MERGE_CM', '15')), g_merge_deg=float(E('RELLOC_GRAPH_MERGE_DEG', '1')), g_merge_age=float(E('RELLOC_GRAPH_MERGE_AGE_CMS', '1')),
                          g_merge_log=float(E('RELLOC_GRAPH_MERGE_LOG_S', '1')),   # _CONFIRM_CM / _DEG: empty = half of RELLOC_CONFIRM_CM / _DEG
                          g_merge_ccm=float(E('RELLOC_GRAPH_MERGE_CONFIRM_CM', '') or c['conf_cm'] / 2), g_merge_cdeg=float(E('RELLOC_GRAPH_MERGE_CONFIRM_DEG', '') or c['conf_deg'] / 2))
            except ValueError: raise SystemExit('RELLOC_GRAPH_MERGE_CM / _DEG / _AGE_CMS / _LOG_S / _CONFIRM_CM / _CONFIRM_DEG: numbers')
            if not (0 <= c['g_merge_cm'] <= 200 and 0 <= c['g_merge_deg'] <= 30 and 0 <= c['g_merge_age'] <= 20 and 0 <= c['g_merge_log'] <= 60 and 0 < c['g_merge_ccm'] <= 200 and 0 < c['g_merge_cdeg'] <= 30):
                raise SystemExit('RELLOC_GRAPH_MERGE_CM 0-200 (0 = no distance limit), RELLOC_GRAPH_MERGE_DEG 0-30 (0 = no yaw limit), RELLOC_GRAPH_MERGE_AGE_CMS 0-20, RELLOC_GRAPH_MERGE_LOG_S 0-60, '
                                 'RELLOC_GRAPH_MERGE_CONFIRM_CM 0-200 (> 0), RELLOC_GRAPH_MERGE_CONFIRM_DEG 0-30 (> 0)')
    if c['conf_mode'] not in ('continuous', 'once'): raise SystemExit(f"RELLOC_CONFIRM_MODE {c['conf_mode']!r}: continuous or once")
    if not (0 < c['conf_cm'] <= 100 and 0 < c['conf_deg'] <= 30 and 0 < c['maint_w'] <= 1 and 0 < c['wd_cm'] <= 200 and 0 < c['wd_deg'] <= 30):
        raise SystemExit('RELLOC_CONFIRM_CM / _DEG, RELLOC_MAINT_WEIGHT, RELLOC_WITHDRAW_CM / _DEG out of range')
    c['g_thr_dbm'] = None if c['g_thr_dbm'] in ('', 'none') else float(c['g_thr_dbm'])
    if c['local_lo'] and (c['transport'] != 'ros2' or c['ros_domain'] is None):
        raise SystemExit('RELLOC_LOCAL_LOCALHOST=1 needs RELLOC_TRANSPORT=ros2 with its own RELLOC_ROS_DOMAIN')
    if not 1 <= c['nflight'] <= 8: raise SystemExit(f"RELLOC_NFLIGHT {c['nflight']}: requests in flight in the pipelined receiver, 1-8")
    if c['rx_sprio'] > 0: raise SystemExit(f"RELLOC_RX_STREAM_PRIO {c['rx_sprio']}: a CUDA stream priority, 0 (lowest) or negative (higher)")
    return c


def intake_drain(inputs, st, log, limit=512):
    """one pass of the intake thread (RELLOC_INTAKE): every pending message of every input subscription to its handler, the subscriptions
    in their order (the gyro first, then the pose, then the cameras). At most `limit` messages per subscription and pass: what arrives
    meanwhile waits for the next pass. A handler that raises costs that ONE message (counted in st['intake_err'], the first five
    logged): the other messages and the other inputs are still served. (Before 2 Dec 2026 it ended the pass, so an input whose every
    message failed starved the inputs after it.)"""
    for s_, h in inputs:
        for _ in range(limit):
            with s_.handle: r = s_.handle.take_message(s_.msg_type, True)
            if r is None: break
            st['intake'] += 1
            try: h(r[0])
            except Exception as ex:
                st['intake_err'] += 1
                if st['intake_err'] <= 5: log('error', where='intake_msg', err=repr(ex))


def xf_own_process(engine):
    """RELLOC_XFEAT_PROC: does the image stage (XFeat with its DLA engines) run in its own process (live/xfeat_proc.py)?
    1 (default; the arrangement chosen for flight on 1 Dec 2026) = whenever a DLA engine is used. With the engines built since 1 Dec 2026
    the helper takes the node's own MPS priority: the receiver no longer shares its process with the stage, and the first lock comes
    about 0.1 s earlier than with the stage in the node (0.7 GB more memory; review24/latency/RESULT.txt 9e). With a DLA engine that holds TensorRT's own image
    normalisation (built before 1 Dec 2026: paths.has_trt_norm) the helper runs at MPS client priority 0, because such an engine in an
    MPS client that is BELOW another client (CUDA_MPS_CLIENT_PRIORITY 1 beside the VIO's 0) can stop the GPU for every client
    (review24/latency/RESULT.txt 9). auto = own process only in that dangerous case (such an engine, an MPS server, a client priority
    above 0); 0 = never (the stage stays in the node). Empty = the default."""
    v = (E('RELLOC_XFEAT_PROC', '') or '').strip().lower() or '1'
    if not engine or not any(c is not None for _, c in paths.engine_parts(engine)) or v in ('0', 'off', 'no'): return False
    if v in ('1', 'on', 'yes'): return True
    if not paths.has_trt_norm(engine): return False          # auto: engines without TensorRT's normalisation kernel have nothing to protect
    m = mps_state()
    return bool(m['server']) and m['client_priority'].isdigit() and int(m['client_priority']) > 0


def xf_unprotected(engine, own_process):
    """the one arrangement that can stop the GPU for every MPS client (review24/latency/RESULT.txt 9): an engine that holds TensorRT's own
    image normalisation (paths.has_trt_norm: every engine built before 1 Dec 2026, and the GPU-only engine) running INSIDE this process
    while this process is an MPS client below another one. Returns the warning text, or None when the arrangement is not this one."""
    if not engine or own_process or not paths.has_trt_norm(engine): return None
    m = mps_state()
    if not (m['server'] and m['client_priority'].isdigit() and int(m['client_priority']) > 0): return None
    dla = any(c is not None for _, c in paths.engine_parts(engine))
    return (f"the XFeat engine {engine} holds TensorRT's image normalisation (a GPU kernel whose blocks wait for each other) and runs inside this "
            f"process at CUDA_MPS_CLIENT_PRIORITY={m['client_priority']}, below another MPS client: this can stop the GPU for every client. "
            + ('Rebuild the engines (scripts/build_xfeat_engine.py --dla) or leave RELLOC_XFEAT_PROC at its default (1).' if dla else
               'Use the DLA engines (scripts/build_xfeat_engine.py --dla); the GPU-only engine is not protected.'))


def mps_state():
    """how this process will meet the GPU's other users: the CUDA MPS server it joins (control pipe in CUDA_MPS_PIPE_DIRECTORY, default
    /tmp/nvidia-mps) and its client priority. Without a server every GPU process has its own context and they take turns on the GPU
    (time slicing): beside the GPU-tracking flight VIO that doubled relloc's solve time and overflowed its queue (explain 7.34 J)."""
    import socket
    pd = E('CUDA_MPS_PIPE_DIRECTORY', '') or '/tmp/nvidia-mps'; up = False
    try:
        sk = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); sk.settimeout(0.5); sk.connect(os.path.join(pd, 'control')); sk.close(); up = True   # a stale socket file refuses
    except OSError: pass
    return {'pipe_dir': pd, 'server': up, 'client_priority': E('CUDA_MPS_CLIENT_PRIORITY', '0') or '0'}


def main():
    C = config(); cal = CAL.load_flight_folder(C['flight_dir'])
    td = float(C['td']) if C['td'] else cal.td
    if C['imu'] is None: C['imu'] = cal.imu_topic or '/fmu/out/sensor_combined'     # the estimator's own IMU topic when its yaml names one
    if C['imu_type'] is None: C['imu_type'] = cal.imu_msg_type or 'px4_msgs/msg/SensorCombined'
    cams = [x.strip() for x in C['cams'].split(',') if x.strip()] if C['cams'] else (cal.topics or [f'/oak_ffc_4p_driver_node/CAM_{x}/compressed' for x in 'ABCD'[:cal.ncam]])
    cam_type = C['cam_type'] or cal.msg_type or ('sensor_msgs/msg/CompressedImage' if cams[0].endswith('compressed') else 'sensor_msgs/msg/Image')
    if len(cams) != cal.ncam: raise SystemExit(f'{len(cams)} camera topics for {cal.ncam} cameras')
    dest = TR.parse_dest(C['dest'], C['port']); peers_ok = {int(x) for x in C['peers'].split(',') if x.strip()} or None
    if C['transport'] == 'udp': link = {'udp_port': C['port'], 'udp_dest': [f'{h}:{p}' for h, p in dest]}
    else:
        dom = C['ros_domain']
        link = {'ros2': {'domain': dom if dom is not None else f"the node's (ROS_DOMAIN_ID={E('ROS_DOMAIN_ID', '0') or '0'}): the domain_bridge must forward /relloc/dg/d<k>",
                         'topic': f"{TR.Ros2.PREFIX}{C['id']}", 'peers': sorted(peers_ok - {C['id']}) if peers_ok else 'discovered every 2 s',
                         'qos': f"best effort, keep last {C['ros_depth']}, volatile", 'message': f'{TR.Ros2.MSG}, one per datagram'}}
    engine, how = paths.xfeat_backend(C['engine'], cal.ncam, (cal.W, cal.H))          # TensorRT by default once the drone has its engine
    summary = {'drone': C['id'], 'calibration': cal.source, 'cameras': cal.ncam, 'image': [cal.W, cal.H], 'lens_terms': cal.has_terms, 'td_s': td,
               'camera_topics': cams, 'camera_msg_type': cam_type, 'vio_pose': f"{C['pose']} ({C['pose_type']})", 'imu': f"{C['imu']} ({C['imu_type']})" if C['imu'] else 'none: attitude interpolated between VIO poses',
               'transport': C['transport'], **link,
               'peers': sorted(peers_ok) if peers_ok else 'any', 'primary_output': '6dof' if C['six'] else '4dof', 'takeoff_hold_s': C['hold'],
               'takeoff_dz_m': C['dz'], 'parallax_floor_deg': {'until_takeoff_plus_s': C['early_s'], 'early': C['parmin_early'], 'after': C['parmin']},
               'memory': {'store_gate_deg': C['mem_gate'], 'keeps_fresh_depths': True, 'shared': C['mem_shared']}, 'log_dir': C['log_dir'], 'max_queue_s': C['max_queue_s'],
               **({'lock_rule': 'C1 (core/c1.py: one-rule family + depth-aware pool + repeated bit; explain 7.38 D8)'} if C['c1'] else {}),
               **({'lock_rule': 'solo (core/c1.py SoloLock: one solve with st6 <= 2.5 mm + 1 mm x z; explain 7.38 D18)'} if C['solo'] else {}),
               **({'lock_rule': 'round 15 (rule15.PeerLock)'} if not (C['c1'] or C['solo']) else {}),
               'topic_prefix': C['topic'], 'sim_time': C['sim_time'],
               'xfeat': (f'TensorRT {engine} ({how}, ' + ('DLA core ' + '+'.join(str(c) for _, c in paths.engine_parts(engine)) if all(c is not None for _, c in paths.engine_parts(engine)) else 'GPU') + ')') if engine else f'torch (batched): {how}',
               'xfeat_process': xf_own_process(engine), 'xfeat_warning': xf_unprotected(engine, xf_own_process(engine)),
               'keyframes_hz': C['kf_hz'], 'nearest_first': {'on': C['nearest'], 'min_inliers': C['near_inl']},
               'receiver': ({'pipelined': True, 'in_flight': C['nflight'], 'c_stage': 'worker process' if C['cproc'] else 'thread', 'stream_priority': C['rx_sprio']}
                            if C['pipe'] else {'pipelined': False}), 'sched_block': C['sched_block'], 'mps': mps_state(), 'cpus': sorted(os.sched_getaffinity(0))}
    summary['latency'] = {'fast': fast_on(), **{k.replace('RELLOC_', '').lower(): E(k, '0') for k, _ in FAST_SET}}   # README "Latency"
    print('[relloc] ' + json.dumps(summary), flush=True)
    if C['transport'] == 'udp' and any(h == '255.255.255.255' or h.endswith('.255') for h, _ in dest):
        print('[relloc] WARNING: broadcast destination: on Wi-Fi broadcast frames go at the basic rate without retries; ~1.7 Mbit/s per drone may not fit. Prefer RELLOC_DEST=<peer>:<port>,...', flush=True)
    if C['transport'] == 'ros2':
        if C['ros_domain'] is None: print("[relloc] ros2 in the node's own domain (RELLOC_ROS_DOMAIN empty): the peers hear this drone only through the fleet's domain_bridge (README)", flush=True)
        elif C['ros_domain'] > 101: print(f"[relloc] WARNING: RELLOC_ROS_DOMAIN {C['ros_domain']} > 101: its DDS ports can collide with Linux's ephemeral ports", flush=True)
        elif str(C['ros_domain']) == (E('ROS_DOMAIN_ID', '0') or '0'): print(f"[relloc] WARNING: RELLOC_ROS_DOMAIN {C['ros_domain']} = this drone's ROS_DOMAIN_ID: the other drones' relloc join this drone's domain", flush=True)
        if C['ros_depth'] < 72: print(f"[relloc] WARNING: RELLOC_ROS_DEPTH {C['ros_depth']} < 72 (two bursts of 36 datagrams): a peer's burst can overwrite the one before", flush=True)
    if engine is None and how.startswith('auto'):
        print(f'[relloc] WARNING: XFeat runs in PyTorch ({how}); at the fleet\'s 612-MHz GPU cap the sender is estimated to exceed the '
              '0.2-s keyframe interval (README, Limits)', flush=True)
    if not C['imu']: print('[relloc] WARNING: no IMU topic: the attitude between VIO poses is interpolated (tilt error ~3x in the replay test)', flush=True)
    if not summary['mps']['server']:
        print(f"[relloc] WARNING: no CUDA MPS server at {summary['mps']['pipe_dir']}: relloc and the VIO get separate GPU contexts and take turns "
              'on the GPU (relloc solves ~2x slower, its queue overflows beside the flight VIO). Start the server before the VIO and relloc '
              '(scripts/mps.sh start) and give both the same CUDA_MPS_PIPE_DIRECTORY (README, GPU sharing)', flush=True)
    elif summary['mps']['client_priority'] != '1':
        print('[relloc] WARNING: CUDA_MPS_CLIENT_PRIORITY is not 1: relloc\'s kernels do not yield to the VIO\'s (scripts/run_relloc.sh sets it)', flush=True)
    if '--check' in sys.argv: return
    os.environ.setdefault('CAPTURE_MODE', 'thread_local')
    os.environ['RELLOC_SCHED_BLOCK'] = '1' if C['sched_block'] else '0'   # the C worker process reads it
    if C['sched_block']:   # blocking host waits for the GPU (no core spins in a sync), set before this process creates its CUDA context
        from live import pipe_cuda; SB = pipe_cuda.sched_block()
    else: SB = None

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CompressedImage, Image
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from sensor_msgs.msg import Imu
    from geometry_msgs.msg import TransformStamped, PointStamped
    from std_msgs.msg import String
    import cv2, torch, heapq
    from scipy.spatial.transform import Rotation as Rot
    cwd = os.getcwd()
    import orin_dump as RX, packet_codec as PC, node15                                        # orin_dump changes to its own directory
    os.chdir(cwd)
    from live import sender as SND, receiver as RCV, six as SIX, graph as GRM
    from modules.xfeat import XFeat

    if C['graph']:
        summary['graph'] = {'rank': C['g_rank'], 'path': C['g_path'], 'drop': C['g_drop'], 'loop_cm': C['g_loop_cm'], 'loop_deg': C['g_loop_deg'], 'hyst_db': C['g_hyst_db'],
                            'thr_dbm': C['g_thr_dbm'], 'ttl_s': C['g_ttl'], 'top': C['g_top'], 'search': C['g_search'], 'update': C['g_update'], 'hb_hz': C['hb_hz'],
                            'radio_if': C['radio_if'] or 'auto (the ad-hoc interface, if any)'}
        if C['g_merge']:   # merge mode (the record is as before without it)
            summary['graph']['merge'] = {'cm': C['g_merge_cm'], 'deg': C['g_merge_deg'], 'age_cm_s': C['g_merge_age'], 'confirm_cm': C['g_merge_ccm'], 'confirm_deg': C['g_merge_cdeg'], 'log_s': C['g_merge_log']}
    if C['local_lo']: os.environ['ROS_LOCALHOST_ONLY'] = '1'   # the node's own context stays on the drone; the radio context is made with 0
    rclpy.init(args=[a for a in sys.argv if a != '--check'])
    ros = rclpy.create_node(C['name'] or f'relloc_{C["id"]}', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, C['sim_time'] and not C['clock_file'])])
    CLK = [None]
    def now():
        # replays (RELLOC_CLOCK_FILE): the system clock + the offset the player wrote at its start, instead of the 200-Hz /clock topic:
        # the node's time then runs as in flight (no 5-ms steps, no executor load)
        if C['clock_file']:
            if CLK[0] is None:
                try: CLK[0] = float(open(C['clock_file']).read().split()[0])
                except Exception: return time.time()
            return time.time() + CLK[0]
        return ros.get_clock().now().nanoseconds * 1e-9
    def tname(nm):   # the thread's name for top -H / the CPU sampler
        try:
            import ctypes; ctypes.CDLL(None).prctl(15, nm.encode()[:15], 0, 0, 0)
        except Exception: pass
    os.makedirs(C['log_dir'], exist_ok=True)
    LOG = open(os.path.join(C['log_dir'], f'relloc_{C["id"]}_{time.strftime("%Y%m%d_%H%M%S")}.jsonl'), 'w', buffering=1); LL = threading.Lock()
    def log(kind, **kw):
        def cv(v):
            if isinstance(v, np.ndarray): return v.tolist()
            if isinstance(v, (np.floating, np.integer)): return v.item()
            if isinstance(v, (list, tuple)): return [cv(x) for x in v]
            if isinstance(v, dict): return {k: cv(x) for k, x in v.items()}
            return v
        with LL: LOG.write(json.dumps({'ev': kind, 't': now(), 'wall': time.time(), **{k: cv(v) for k, v in kw.items()}}) + '\n')
    log('start', **summary)

    # ---- GPU parts: the receiver's matcher graphs are captured before any other thread runs (DEPLOY_CONFIG, process layout)
    dev = 'cuda'; K_ = 2000 // cal.ncam; L_ = next((b for b in RX.G.BUCKETS if b >= K_), ((K_ + 255) // 256) * 256)
    for Bn in range(1, RX.CAMPAIRS + 1): RX.G._get(Bn, K_, K_, False); RX.G._get(Bn, L_, L_, True)
    torch.cuda.synchronize()
    xf = XFeat(top_k=3000); xf.dev = dev; XT = None
    def load_engine(spec):
        parts = paths.engine_parts(spec)
        if any(c is not None for _, c in parts):   # the backbone on the DLA, one or both cores (live/xfeat_dla.py: the host polls events)
            if xf_own_process(spec):                # ... in its own process (the default; live/xfeat_proc.py: why, and at which MPS priority)
                from live import xfeat_proc
                return xfeat_proc.XFeatProc(spec, cal.ncam, cal.H, cal.W, 3000, log=log)
            from live import xfeat_dla
            return xfeat_dla.XFeatDLA(xf, parts)
        cwd = os.getcwd()
        try: import xfeat_trt                                                                  # xfeat_trt changes to its own directory
        finally: os.chdir(cwd)
        return xfeat_trt.XFeatTRT(xf, spec)
    tried = [engine] if engine else []
    if engine and how == 'auto':   # fallbacks when an engine does not load: the single-core DLA engine, then the GPU engine
        for alt in ('+'.join(os.path.expanduser(x) for x in paths.ENGINE_DLA2_OLD), os.path.expanduser(paths.ENGINE_DLA), os.path.expanduser(paths.ENGINE_DLA_OLD),
                    os.path.expanduser(paths.ENGINE)):
            if alt not in tried and all(os.path.exists(x) for x in alt.split('+')): tried.append(alt)
    for k_, eng_ in enumerate(tried):
        try:
            XT = load_engine(eng_); engine = eng_; break
        except Exception as e:                                       # no TensorRT, or an engine built for another GPU / DLA or TensorRT version
            if how != 'auto': raise
            nxt = tried[k_ + 1] if k_ + 1 < len(tried) else None
            print(f"[relloc] WARNING: TensorRT engine {eng_} not usable ({type(e).__name__}: {e}): XFeat runs {'with ' + nxt if nxt else 'in PyTorch'}", flush=True)
            log('xfeat_fallback', engine=eng_, error=f'{type(e).__name__}: {e}', next=nxt or 'torch')
    XP_MODE = XT is not None and hasattr(XT, 'shm_in')   # the image stage in its own process: 8-bit images in, keypoints / scores / descriptors back
    w_ = xf_unprotected(engine if XT is not None else None, XP_MODE)
    if w_: print(f'[relloc] WARNING: {w_}', flush=True); log('warning', where='xfeat', msg=w_)
    log('xfeat', engine=engine if XT is not None else None, dla_cores=[c for _, c in paths.engine_parts(engine)] if XT is not None else None, own_process=XP_MODE,
        process_priority=XT.prio if XP_MODE else None)
    from concurrent.futures import ThreadPoolExecutor
    POOL = ThreadPoolExecutor(cal.ncam, thread_name_prefix='relloc-jpeg', initializer=lambda: tname('rl-jpeg'))
    def decode(raw):   # one serialized image message -> 8-bit grey image (H, W)
        from rclpy.serialization import deserialize_message
        if cam_type.endswith('CompressedImage'):
            d = bytes(deserialize_message(raw, CompressedImage).data); soi = d.find(b'\xff\xd8\xff'); d = d if soi < 0 else d[soi:]
            return cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_GRAYSCALE)
        m = deserialize_message(raw, Image)
        if m.encoding not in ('mono8', '8UC1'): raise ValueError(f'image encoding {m.encoding}: mono8 expected')
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width].copy()
    S = SND.LiveSender(cal.ncam, cal.W, cal.H, C['id'], parmin=C['parmin'], parmin_early=C['parmin_early'], mem_gate=C['mem_gate'], pad=C['tri_pad'], mem_shared=C['mem_shared'], c1=C['c1']); S.CAPTURE_MODE = os.environ['CAPTURE_MODE']
    S.TWIN = C['fast_side']
    P_ = np.load(paths.PCA); codec = PC.Codec(P_['mu'], P_['basis'], cal.W, cal.H)
    codec._mut = torch.from_numpy(codec.mu).to(dev); codec._Bt = torch.from_numpy(codec.B).to(dev)   # before any thread builds a side (they were made at first use)
    own_pc = cal.peer_calib(node15)
    # RELLOC_RAY_LUT: the sender's pixel -> ray of every whole pixel, once at start (XFeat's keypoints are whole pixels); the same function
    # on the same numbers, so the rays are those of the direct call (checked at start on 20,000 pixels per camera; RELLOC_RAY_LUT_CHECK=1
    # compares every keyframe). Saves the ~11 ms per keyframe the KB4 inversion takes on the Orin.
    RAYLUT = None; LUTN = collections.Counter()
    if C['ray_lut'] or C['fast_side']:
        t_l = time.perf_counter(); RAYLUT = []; eq = []
        vv, uu = np.mgrid[0:cal.H, 0:cal.W]; UV = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64); rng_l = np.random.default_rng(0)
        for c in range(cal.ncam):
            T_ = np.concatenate([cal.unproject(c, UV[a:a + 65536]) for a in range(0, len(UV), 65536)]).reshape(cal.H, cal.W, 3); RAYLUT.append(T_)   # float64
            ii = rng_l.integers(0, len(UV), 20000); eq.append(bool(np.array_equal(cal.unproject(c, UV[ii]), T_.reshape(-1, 3)[ii], equal_nan=True)))
        log('ray_lut', build_s=round(time.perf_counter() - t_l, 2), equal=eq, mb=round(sum(t.nbytes for t in RAYLUT) / 1e6, 1))
        if not all(eq): print('[relloc] WARNING: the ray table differs from the direct rays; the direct call is used', flush=True); RAYLUT = None
        del UV, vv, uu
    def own_rays64(c, kp):
        """camera-frame unit rays (n, 3) float64 of the own camera c at the packet's whole pixels: the table, else node15's direct call."""
        if RAYLUT is not None and len(kp):
            ki = np.round(np.asarray(kp, np.float64)).astype(np.int64)
            if ki[:, 0].min() >= 0 and ki[:, 1].min() >= 0 and ki[:, 0].max() < cal.W and ki[:, 1].max() < cal.H: return RAYLUT[c][ki[:, 1], ki[:, 0]]
        return own_pc.rays_cam(c, kp)
    def rays_of(c, kp):
        """unit rays (n, 3) float32 of camera c's keypoints kp (n, 2) float32: the table for whole pixels inside the image, else the direct call."""
        if RAYLUT is not None and C['ray_lut'] and len(kp):
            ki = kp.astype(np.int64)
            if np.array_equal(ki, kp) and ki[:, 0].min() >= 0 and ki[:, 1].min() >= 0 and ki[:, 0].max() < cal.W and ki[:, 1].max() < cal.H:
                b = RAYLUT[c][ki[:, 1], ki[:, 0]].astype(np.float32); LUTN['lut'] += 1
                if C['ray_lut_check']:
                    LUTN['checked'] += 1; LUTN['diff'] += int(not np.array_equal(b, cal.unproject(c, kp.astype(np.float64)).astype(np.float32), equal_nan=True))
                return b
            LUTN['direct'] += 1
        return cal.unproject(c, kp.astype(np.float64)).astype(np.float32)
    OWN = {}; OL = threading.Lock()
    FSC = collections.Counter(); FSL = threading.Lock()   # RELLOC_FAST_SIDE_CHECK: sides built both ways and compared
    def fsc(key, flag=True):
        if flag:
            with FSL: FSC[key] += 1
    def searching():
        """True while this drone searches another one (graph mode: a search job; else any peer without a lock): then every own keyframe's
        solve side is wanted at once; otherwise it is built when a solve asks for it."""
        try: return bool(GR.S) if GR is not None else any(not p_.lock.locked for p_ in list(nd.peers.values()))
        except Exception: return True
    def own_side(e):
        """side A of an own keyframe, built once: by the first solve that needs it (P stage), ahead of it by the prep thread (RELLOC_PREP), or
        by the sender right after its packet (RELLOC_OWN_EARLY)."""
        with e['lk']:
            if e['A'] is None:
                _t0 = time.perf_counter(); pf = {}
                if C['fast_side']:
                    _d = e.get('dec') if e.get('dec') is not None else node15.decode_kf(codec, e['dg']); _t1 = time.perf_counter()
                    A_ = node15.peer_side_fast(_d, own_pc, codec, prof=pf, rays_fn=own_rays64)
                    if C['fast_side_check']:
                        ref = codec.decode_v3(e['dg'], reconstruct=False); fsc('checked_a')
                        same_d = ref['hdr'] == _d['hdr'] and len(ref['cams']) == len(_d['cams']) and all(np.array_equal(x[k], y[k], equal_nan=True) and x[k].dtype == y[k].dtype
                                                                                                         for x, y in zip(ref['cams'], _d['cams']) for k in ('kpts', 'q', 'step', 'depth'))
                        same_a = node15.side_equal(A_, node15.peer_side(ref, own_pc, codec)); fsc('diff_dec', not same_d); fsc('diff_a', not same_a)
                else:
                    _d = node15.decode_kf(codec, e['dg']); _t1 = time.perf_counter(); A_ = node15.peer_side(_d, own_pc, codec, prof=pf)
                _t2 = time.perf_counter()
                if C['c1']: node15.attach_rep(A_, _d['cams'], e.get('bits'))
                if C['prep'] or C['own_early']: torch.cuda.current_stream().synchronize()   # built on another thread's stream than the P stage's
                e['A'] = A_
                e['pf'] = {'dec': round(1e3 * (_t1 - _t0), 1), 'rays': round(pf.get('rays', 0.0), 1), 'gpu': round(pf.get('gpu', 0.0), 1), 'sync': round(1e3 * (time.perf_counter() - _t2), 1),
                           'thr': threading.current_thread().name[-4:]}
        return e['A']
    def own(i):
        with OL: e = OWN.get(i)
        if e is None: return (float(nd.own_t[i]), (0.0,) * 6, {}, None)
        return (e['t'], e['pose'], own_side(e), e['health'])
    def build_b(dec, p, pf):
        if not C['fast_side']: B_ = node15.peer_side(dec, p.calib, p.codec, prof=pf)
        else:
            B_ = node15.peer_side_fast(dec, p.calib, p.codec, prof=pf)
            if C['fast_side_check']: same_b = node15.side_equal(B_, node15.peer_side(dec, p.calib, p.codec)); fsc('checked_b'); fsc('diff_b', not same_b)
        if C['c1']: node15.attach_rep(B_, dec['cams'], dec.get('bits'))
        return B_
    def side_b(dec, p):
        """side B of a received keyframe: built once per decoded keyframe (the P stage, or the prep thread ahead of it), reused by every
        solve of that keyframe (the solve only reads it)."""
        lk = dec.get('_lk')
        if lk is None: return build_b(dec, p, {})
        with lk:
            if dec.get('_B') is None:
                pf = {}; B_ = build_b(dec, p, pf); _t3 = time.perf_counter(); torch.cuda.current_stream().synchronize(); dec['_B'] = B_
                dec['_pf'] = {'rays': round(pf.get('rays', 0.0), 1), 'gpu': round(pf.get('gpu', 0.0), 1), 'sync': round(1e3 * (time.perf_counter() - _t3), 1), 'thr': threading.current_thread().name[-4:]}
        return dec['_B']
    nd = RCV.LiveNode(codec, RX.solve, own, [], win=0.25, rule=None, clock_free=True, own_id=C['id'], rig=CAL.RIG, own_fx=cal.fx, pair_protocol=not C['graph'], maint_free=C['graph'], six_primary=C['six'],
                      nearest_first=C['nearest'], near_min_inl=C['near_inl'], c1=C['c1'], solo=C['solo'],
                      link_kw={'m': C['conf_cm'] / 100.0, 'd': C['conf_deg'], 'continuous': C['conf_mode'] == 'continuous', 'fuse': C['conf_fuse']},
                      maint_kw={'weight': C['maint_w'], 'withdraw_m': C['wd_cm'] / 100.0, 'withdraw_deg': C['wd_deg']})
    SQ = RCV.LiveQueue(nd)
    if C['c1']:   # the pool count's CUDA kernels load on their first call: here, not at the first pool update in flight
        import c1 as C1M; C1M.warmup()
    PIPE = None
    if C['pipe']:   # the pipelined receiver (live/pipe.py): P -> G -> C stages, up to RELLOC_NFLIGHT requests in flight, C in a worker process
        from live import pipe as LP
        assert nd.pf_gate == 0, 'pipelined receiver: the prefilter gate (pf_gate) is not wired'
        chk = E('RELLOC_PIPE_CHECK', '0') == '1'
        if chk and C['nflight'] != 1: raise SystemExit('RELLOC_PIPE_CHECK=1 needs RELLOC_NFLIGHT=1 (the check runs the serial solve while the G stage is idle)')
        PIPE = LP.LivePipe(prio=C['rx_sprio'], cproc=C['cproc'], check=chk)
        log('pipeline', in_flight=C['nflight'], stream_priority=PIPE.prio, c_worker=None if PIPE.cw is None else PIPE.cw.hello, sched_block=SB)
    PIPE_EV = PIPE.ev if PIPE is not None else threading.Event()   # set by the sender when it hands a keyframe on: the receiver loop wakes at once
    if C['transport'] == 'udp': tx = TR.Udp(C['port'], dest, now)
    else: tx = TR.Ros2(C['id'], now, domain=C['ros_domain'], peers=peers_ok, depth=C['ros_depth'], graph=C['graph'], local_lo=C['local_lo'])
    EVLOOP = bool(C['event_loop'] and C['event'] and hasattr(tx, 'notify') and PIPE is not None)   # needs event sharing (no held heartbeat) and a transport that wakes the loop
    if EVLOOP: tx.notify = PIPE_EV.set
    log('transport', transport=C['transport'], rx_thread=tx.th.native_id, **(link if C['transport'] == 'udp' else {'ros2': tx.describe()}))   # rx_thread: Linux thread id (top -H)

    # ---- ROS inputs
    vb = VIO.VioBuffer(bias_at_pose=C['pose_late']); st = collections.Counter(); ready_rx = threading.Event(); stop = threading.Event()
    # RELLOC_INTAKE=1: the node's inputs (images, IMU, VIO pose) are taken by one thread from a wait set, as live/transport.py takes the
    # datagrams, instead of by the rclpy executor (measured on the Orin: the executor thread takes 0.32 of a core for ~330 callbacks a
    # second, all of it with the interpreter lock). Their subscriptions then live on a second node that no executor spins.
    INTAKE = []
    ros_in = None
    if C['intake']:
        try:   # the wait set the intake thread needs is tried here: without it the inputs stay on the executor, as before
            from rclpy.impl.implementation_singleton import rclpy_implementation as _rclpy_t
            from rclpy.guard_condition import GuardCondition as _GC_t
            ros_in = rclpy.create_node((C['name'] or f'relloc_{C["id"]}') + '_in', enable_rosout=False, start_parameter_services=False)
            _gc_t = _GC_t(None, None, context=ros_in.context); _w_t = _rclpy_t.WaitSet(0, 1, 0, 0, 0, 0, ros_in.context.handle)
            with _gc_t.handle, ros_in.context.handle: _w_t.clear_entities(); _w_t.add_guard_condition(_gc_t.handle); _w_t.wait(0)
        except Exception as ex:
            print(f'[relloc] WARNING: RELLOC_INTAKE=1 but no wait set in this rclpy ({ex!r}): the inputs stay on the executor', flush=True); log('error', where='intake_setup', err=repr(ex))
            try:
                if ros_in is not None: ros_in.destroy_node()   # no empty relloc_<id>_in left in the ROS graph
            except Exception: pass
            ros_in = None
    def sub_in(mt, topic, fn_msg, qos_, fn_raw=None, first=False):
        """an input subscription: fn_raw(serialized message) when given, else fn_msg(message). On the node's executor, or (RELLOC_INTAKE) on
        the intake thread, which always takes the serialized message."""
        if ros_in is None: return ros.create_subscription(mt, topic, fn_raw if fn_raw is not None else fn_msg, qos_, raw=fn_raw is not None)
        from rclpy.serialization import deserialize_message as _dmi
        h = fn_raw if fn_raw is not None else (lambda raw, mt=mt: fn_msg(_dmi(raw, mt)))
        s_ = ros_in.create_subscription(mt, topic, lambda raw: None, qos_, raw=True)
        INTAKE.insert(0, (s_, h)) if first else INTAKE.append((s_, h))   # first: drained first at every wake-up (the gyro, before the pose that follows its samples)
        return s_
    def intake_loop():
        tname('rl-in')
        from rclpy.impl.implementation_singleton import rclpy_implementation as _rclpy
        from rclpy.guard_condition import GuardCondition
        from contextlib import ExitStack
        try: ctx = ros_in.context; gc = GuardCondition(None, None, context=ctx); W = _rclpy.WaitSet(len(INTAKE), 1, 0, 0, 0, 0, ctx.handle); subs = [s_ for s_, _ in INTAKE]
        except Exception as ex:
            log('error', where='intake', err='no wait set: ' + repr(ex)); print(f'[relloc] ERROR: the intake thread could not start ({ex!r}): NO images, poses or IMU reach the node', flush=True); return
        while not stop.is_set() and ctx.ok():
            try:
                with ExitStack() as cs:   # the handles stay valid while waited on, as in rclpy's executor
                    for s_ in subs: cs.enter_context(s_.handle)
                    cs.enter_context(gc.handle); cs.enter_context(ctx.handle)
                    W.clear_entities()
                    for s_ in subs: W.add_subscription(s_.handle)
                    W.add_guard_condition(gc.handle); W.wait(100_000_000)
                intake_drain(INTAKE, st, log)
            except Exception as ex:
                if stop.is_set() or not ctx.ok(): break
                st['intake_err'] += 1
                if st['intake_err'] <= 5: log('error', where='intake', err=repr(ex))
                time.sleep(0.02)
    def on_pose(m):   # PoseWithCovarianceStamped and Odometry both carry pose.pose
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9; q = m.pose.pose.orientation; p = m.pose.pose.position
        vb.add(t, (q.x, q.y, q.z, q.w), (p.x, p.y, p.z)); st['vio_poses'] += 1
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=50)
    PT = {'geometry_msgs/msg/PoseWithCovarianceStamped': PoseWithCovarianceStamped, 'nav_msgs/msg/Odometry': Odometry}
    if C['pose_type'] not in PT: raise SystemExit(f"RELLOC_POSE_MSG_TYPE {C['pose_type']}: one of {list(PT)}")
    sub_in(PT[C['pose_type']], C['pose'], on_pose, qos)
    if C['imu']:   # gyro for the attitude between VIO poses, in the estimator's IMU frame and clock (ov_core swarmnxt_msgs.h)
        if C['imu_type'] == 'px4_msgs/msg/SensorCombined':
            from px4_msgs.msg import SensorCombined
            def on_imu(m): vb.add_gyro(m.timestamp * 1e-6, (m.gyro_rad[0], -m.gyro_rad[1], -m.gyro_rad[2])); st['imu'] += 1   # FRD -> FLU
            if C['imu_raw']:
                # RELLOC_IMU_RAW: the two fields straight from the serialized message (little-endian CDR: uint64 timestamp at byte 4,
                # float32[3] gyro_rad at byte 12), no message object ~190 times a second; the first 200 are compared with the deserialized ones
                import struct as _st
                from rclpy.serialization import deserialize_message as _dm
                def on_imu_raw(raw):
                    if st['imu_raw_diff'] == 0 and len(raw) >= 24 and raw[0] == 0 and raw[1] == 1:
                        ts_, = _st.unpack_from('<Q', raw, 4); gx, gy, gz = _st.unpack_from('<3f', raw, 12)
                        if st['imu_raw_checked'] < 200:
                            m = _dm(raw, SensorCombined); st['imu_raw_checked'] += 1
                            if not (m.timestamp == ts_ and float(m.gyro_rad[0]) == gx and float(m.gyro_rad[1]) == gy and float(m.gyro_rad[2]) == gz):
                                st['imu_raw_diff'] += 1; log('error', where='imu_raw', err='the serialized message does not have the expected layout: deserialized messages from now on')
                                print('[relloc] WARNING: RELLOC_IMU_RAW: unexpected SensorCombined layout; the gyro is read from deserialized messages', flush=True); on_imu(m); return
                        vb.add_gyro(ts_ * 1e-6, (gx, -gy, -gz)); st['imu'] += 1
                    else: on_imu(_dm(raw, SensorCombined))
                sub_in(SensorCombined, C['imu'], None, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=200), fn_raw=on_imu_raw, first=True)
            else: sub_in(SensorCombined, C['imu'], on_imu, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=200), first=True)
        elif C['imu_type'] == 'sensor_msgs/msg/Imu':
            def on_imu(m): vb.add_gyro(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)); st['imu'] += 1
            sub_in(Imu, C['imu'], on_imu, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=200), first=True)
        else: raise SystemExit(f"RELLOC_IMU_MSG_TYPE {C['imu_type']}: px4_msgs/msg/SensorCombined or sensor_msgs/msg/Imu")
    FS = {}; FL = threading.Lock(); FQ = collections.deque(maxlen=1); FC = threading.Condition(FL); last_kf = [-1e18]
    # keyframes on a 1/RELLOC_KF_HZ grid of image times: an image set is kept when its stamp reaches the next grid time (minus 13 ms, 0.4 of a
    # 30-Hz frame); the grid restarts at the kept stamp after a gap. 5 Hz keeps every 6th set of a 30-Hz camera, as the rule before (>= 0.199
    # s after the last kept one); 4 Hz keeps 7 and 8 sets apart in turn (0.233 / 0.267 s, 4.0 per second on average).
    KF_P = 1.0 / C['kf_hz']; KF_TOL = 0.013; next_kf = [-1e18]
    # images arrive serialized (raw=True): the executor thread only reads the stamp from the CDR header (Header.stamp leads both message
    # types); the four images of a kept set are deserialized and decoded on the sender's pool. At 30 Hz x 4 cameras this keeps the
    # executor thread from losing images while the sender and receiver threads hold the interpreter.
    MT = CompressedImage if cam_type.endswith('CompressedImage') else Image
    import struct
    from rclpy.serialization import deserialize_message
    def stamp_of(raw):
        if len(raw) >= 12 and raw[0] == 0 and raw[1] == 1: sec, nsec = struct.unpack_from('<iI', raw, 4)   # CDR little endian
        else: h = deserialize_message(raw, MT).header.stamp; sec, nsec = h.sec, h.nanosec
        return sec * 1_000_000_000 + nsec
    def on_img(c, raw):
        ts = stamp_of(raw); st[f'img{c}'] += 1
        with FL:
            e = FS.setdefault(ts, [None] * cal.ncam); e[c] = raw
            if all(x is not None for x in e):
                del FS[ts]
                tsec = ts * 1e-9
                if tsec >= next_kf[0] - KF_TOL:
                    next_kf[0] = next_kf[0] + KF_P if tsec < next_kf[0] + KF_P - KF_TOL else tsec + KF_P
                    last_kf[0] = ts
                    if FQ: st['kf_dropped_busy'] += 1
                    FQ.append((ts, e)); FC.notify()
            for k in [k for k in FS if k < ts - 1_000_000_000]: del FS[k]; st['img_incomplete'] += 1
    for c, tp in enumerate(cams): sub_in(MT, tp, None, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=30), fn_raw=lambda m, c=c: on_img(c, m))

    # ---- ROS outputs
    pubs = {}
    def pub_for(pid):
        if pid not in pubs:
            b = f'{C["topic"]}/peer{pid}'
            pubs[pid] = {k: ros.create_publisher(TransformStamped, f'{b}/{k}', 10) for k in ('transform', 'transform_4dof', 'transform_6dof', 'transform_confirmed')}
            pubs[pid]['position'] = ros.create_publisher(PointStamped, f'{b}/position', 10)
        return pubs[pid]
    pub_status = ros.create_publisher(String, f'{C["topic"]}/status', 10)
    def tf_msg(pid, R, t, stamp):
        m = TransformStamped(); m.header.stamp.sec = int(math.floor(stamp)); m.header.stamp.nanosec = int((stamp - math.floor(stamp)) * 1e9)
        m.header.frame_id = 'global'; m.child_frame_id = f'peer{pid}/global'; q = Rot.from_matrix(R).as_quat()
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (float(v) for v in t)
        m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = (float(v) for v in q); return m
    def Rz(yaw_deg): return Rot.from_euler('z', yaw_deg, degrees=True).as_matrix()
    LAST = {}
    def publish(pid, t):
        s = nd.state(pid); P = pub_for(pid)
        key = (s['status'], None if s['e4'] is None else tuple(s['e4']), None if s['e6'] is None else tuple(s['e6']), None if s['adopted'] is None else tuple(s['adopted']), None if s['conf4'] is None else tuple(s['conf4']))
        if LAST.get(pid) == key: return s
        LAST[pid] = key
        if GR is None:   # graph mode: publish_graph() publishes every transform (own lock, adopted or chained)
            if s['e4'] is not None: P['transform_4dof'].publish(tf_msg(pid, Rz(s['e4'][0]), s['e4'][1:4], t))
            if s['e6'] is not None: P['transform_6dof'].publish(tf_msg(pid, s['e6'][:9].reshape(3, 3), s['e6'][9:12], t))
            prim = (s['e6'][:9].reshape(3, 3), s['e6'][9:12]) if (C['six'] and s['e6'] is not None) else ((Rz(s['e4'][0]), s['e4'][1:4]) if s['e4'] is not None else None)
            if prim is not None: P['transform'].publish(tf_msg(pid, *prim, t))
            if s['conf4'] is not None: P['transform_confirmed'].publish(tf_msg(pid, Rz(s['conf4'][0]), s['conf4'][1:4], t))
        log('output', peer=pid, status=s['status'], confirmed=s['confirmed'], source=s['source'], e4=s['e4'], e6=s['e6'], adopted=s['adopted'], degraded=s['degraded'], conf4=s['conf4'],
            tilt6_deg=None if s['e6'] is None else SIX.tilt_deg(s['e6']), n_lock=s['n_lock'], n_withdraw=s['n_withdraw'], n_shadow_withdraw=s['n_shadow_withdraw'])
        return s
    HDR = {}; GLOG = {}   # GLOG: merge mode, per peer the last output logged (its route and marks, its time)
    def publish_graph(y, t):
        """graph mode: the transform of drone y's VIO world into this one, along the graph's path (own lock, adopted or chained)."""
        o = GR.out.get(y); P = pub_for(y)
        if o is None: GLOG.pop(y, None); log('output_graph', peer=y, route=None); return
        X = o['X']; R4 = Rz(X[0]); t4 = np.array(X[1:4]); prim = (R4, t4)
        P['transform_4dof'].publish(tf_msg(y, R4, t4, t))
        s = nd.state(y) if (o['kind'] == 'own' and y in nd.peers) else None
        if s is not None and s['e6'] is not None:
            P['transform_6dof'].publish(tf_msg(y, s['e6'][:9].reshape(3, 3), s['e6'][9:12], t))
            if C['six']: prim = (s['e6'][:9].reshape(3, 3), s['e6'][9:12])
        P['transform'].publish(tf_msg(y, *prim, t))
        if o['checked']: P['transform_confirmed'].publish(tf_msg(y, R4, t4, t))   # since 4 Dec 2026: every edge on the path checked (then also at 5 Hz, graph_step)
        if C['g_merge']:   # merge mode: the transform moves a little at every fit (5 per second and at every lock made or gone); logged at a change of route, mark or locks, and every RELLOC_GRAPH_MERGE_LOG_S
            k = (o['kind'], o['hops'], o['checked'], o.get('locks'), o.get('left_out')); m = GLOG.get(y)
            if m is not None and m[0] == k and t - m[1] < C['g_merge_log']: return
            GLOG[y] = (k, t); log('output_graph', peer=y, route=o['kind'], hops=o['hops'], checked=o['checked'], sigma=o['sigma'], X=list(X), edges=o['edges'], locks=o.get('locks'), left_out=o.get('left_out')); return
        log('output_graph', peer=y, route=o['kind'], hops=o['hops'], checked=o['checked'], sigma=o['sigma'], X=list(X), edges=o['edges'])
    def publish_position(pid, h, t_now=None):
        if GR is not None: return   # graph mode: positions from the heartbeats (10 Hz), on_hb()
        s = nd.state(pid)
        if not s['locked']: return
        if s['conf4'] is not None: pub_for(pid)['transform_confirmed'].publish(tf_msg(pid, Rz(s['conf4'][0]), s['conf4'][1:4], t_now if t_now is not None else now()))   # 5 Hz while confirmed
        p = np.array([h['x'], h['y'], h['z']])
        x = (s['e6'][:9].reshape(3, 3) @ p + s['e6'][9:12]) if (C['six'] and s['e6'] is not None) else (Rz(s['e4'][0]) @ p + s['e4'][1:4])
        tp = nd._peer_time(nd.peers[pid], h)   # the peer's keyframe time on this drone's clock (node15's clock-offset estimate)
        m = PointStamped(); m.header.stamp.sec = int(math.floor(tp)); m.header.stamp.nanosec = int((tp - math.floor(tp)) * 1e9); m.header.frame_id = 'global'
        m.point.x, m.point.y, m.point.z = (float(v) for v in x); pub_for(pid)['position'].publish(m)

    # ---- sender thread
    hs = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1]) if C['prio'] else torch.cuda.current_stream()   # the highest stream priority
    hsE = (torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1]) if C['prio'] else torch.cuda.Stream()) if C['own_early'] else hs   # RELLOC_OWN_EARLY without a prep thread
    OQ = collections.deque(); air = {'epoch': None, 't_off': None, 'floor': None}; kidx = [0]; tim = collections.deque(maxlen=200); LAT = collections.deque(maxlen=50)
    # the dumps (live/dump.py): RELLOC_TX_DUMP every sent keyframe's datagrams with their send time, RELLOC_RX_DUMP every datagram
    # received with its arrival time and topic. Each is written by a thread of its own: the sender and the receiver never wait for the
    # disk, and a dump that cannot be created or written costs the dump, never relloc.
    from live import dump as DUMP
    def open_dump(path, what):
        if not path: return None
        try: d = DUMP.Writer(os.path.expanduser(path), what)
        except Exception as ex:
            log('error', where=what, err=repr(ex)); print(f'[relloc] WARNING: {what} {path} not written: {ex!r}', flush=True); return None
        log(what, file=d.path); return d
    TXD = open_dump(C['tx_dump'], 'tx_dump'); RXD = open_dump(C['rx_dump'], 'rx_dump')
    def dump_stats():
        return {w: d.stats() for w, d in (('tx', TXD), ('rx', RXD)) if d is not None} or None
    def sender_loop():
        tname('rl-snd')
        while not stop.is_set():
            with FL:
                while not FQ and not stop.is_set(): FC.wait(0.2)
                if stop.is_set(): return
                ts, imgs = FQ.popleft()
            t_img = ts * 1e-9; tq = t_img + td; t0 = time.perf_counter()
            def take_pose():
                """the VIO pose at the keyframe's instant (waits for the pose after it, at most 0.6 s from the keyframe's start), the take-off
                latch and whether this keyframe is sent. Returns None when there is no pose."""
                while (vb.latest() is None or vb.latest() < tq) and time.perf_counter() - t0 < 0.6 and not stop.is_set(): time.sleep(0.002 if late else 0.005)
                P = vb.pose(tq)
                if P is None: return None
                Rwb, pwb, ep, age, dz = P
                # the take-off latch, once: VIO height above its first pose, or above the VIO origin (its initialisation pose); a VIO restart
                # later keeps it. Keyframes before it are processed (triangulation partners of the climb) but not sent.
                if air['t_off'] is None and (dz > C['dz'] or pwb[2] > C['dz']):
                    air['t_off'] = t_img; S.set_floor_switch(tq + C['early_s'])
                    log('takeoff', epoch=ep, dz=dz, z=float(pwb[2]), t_kf=tq, send_from_t_img=t_img + C['hold'], floor_switch_t_kf=tq + C['early_s'])
                    print(f"[relloc] take-off latch: VIO {dz:.2f} m above its first pose; sending from +{C['hold']:g} s; floor {C['parmin_early']:g} -> {C['parmin']:g} deg at +{C['early_s']:g} s", flush=True)
                return Rwb, pwb, ep, age, dz, (air['t_off'] is not None and t_img >= air['t_off'] + C['hold'])   # every keyframe is processed, sent or not
            tpl = 0.0; late = C['pose_late'] and vb.latest() is not None and tq - vb.latest() < 0.5   # images first only while the VIO publishes
            if not late:
                PP = take_pose(); tp = time.perf_counter()
                if PP is None: st['kf_no_pose'] += 1; continue
                Rwb, pwb, ep, age, dz, sending = PP
            else: tp = t0
            try:
                ims = list(POOL.map(decode, imgs))
                for c, im in enumerate(ims):
                    if im is None or im.shape != (cal.H, cal.W): raise ValueError(f'cam{c}: image {None if im is None else im.shape} != {(cal.H, cal.W)}')
                t1 = time.perf_counter(); c1 = time.thread_time(); tu = 0.0
                with torch.cuda.stream(hs):
                    # all cameras in one batch (torch XFeat, or the TensorRT backbone of RELLOC_XFEAT_ENGINE); descriptors and scores
                    # rounded to fp16 as relloc2's md_prep.py stored them
                    if XP_MODE: ta = time.perf_counter(); O = XT.detect(ims, top_k=3000); tb = time.perf_counter()
                    else:
                        x = torch.from_numpy(np.stack(ims)).float()[:, None].to(dev); ta = time.perf_counter()
                        O = XT.detect(x, top_k=3000) if XT is not None else xf.detectAndCompute(x, top_k=3000); tb = time.perf_counter()
                    feats = []
                    for c, o in enumerate(O):
                        kp = (o['keypoints'] if XP_MODE else o['keypoints'].cpu().numpy()).astype(np.float32); u0 = time.perf_counter(); bear = rays_of(c, kp); tu += time.perf_counter() - u0
                        feats.append((o['descriptors'].half().clone(), o['scores'].half().float().clone(), torch.from_numpy(bear).to(dev), kp))
                    tc = time.perf_counter()
                    if late:   # the images were processed first; the pose after the keyframe's instant has usually arrived meanwhile
                        PP = take_pose(); tpl = time.perf_counter() - tc
                        if PP is None: st['kf_no_pose'] += 1; continue
                        Rwb, pwb, ep, age, dz, sending = PP
                    Rm = Rwb.as_matrix(); eul = Rwb.as_euler('ZYX')
                    R_ = np.stack([Rm @ cal.R_bc[c] for c in range(cal.ncam)]).astype(np.float32); p_ = np.stack([pwb + Rm @ cal.p_bc[c] for c in range(cal.ncam)]).astype(np.float32)
                    pb = np.asarray(pwb, np.float32).astype(float); yaw = float(np.float32(eul[0])); rp = np.array([eul[2], eul[1]], np.float32).astype(float)
                    td_ = time.perf_counter(); dg, info = S.keyframe(kidx[0], feats, R_, p_, pb, yaw, rp, tq, float(np.float32(age)), ep)   # header time: IMU clock
                    te = time.perf_counter(); torch.cuda.current_stream().synchronize()
            except Exception as ex:
                st['kf_error'] += 1; log('error', where='sender', err=repr(ex)); continue
            t2 = time.perf_counter(); k = kidx[0]; kidx[0] += 1; ready_rx.set(); tim.append((t1 - t0, t2 - t1))
            # where a keyframe's time goes (ms): the wait for a VIO pose newer than the keyframe, JPEG decode, image upload, XFeat (backbone,
            # incl. the DLA wait; its post-processing is queued), keypoints back + rays (unproject: the CPU part), triangulation + packet
            # (LiveSender.keyframe), the final stream sync; cpu = the sender thread's own CPU time from decode end to the end
            prof = {'pose': round(1e3 * ((tp - t0) + tpl), 1), 'dec': round(1e3 * (t1 - tp), 1), 'up': round(1e3 * (ta - t1), 1), 'xf': round(1e3 * (tb - ta), 1),
                    'kp': round(1e3 * (tc - tb), 1), 'unproj': round(1e3 * tu, 1), 'kf': round(1e3 * (te - td_), 1), 'sync': round(1e3 * (t2 - te), 1),
                    'cpu': round(1e3 * (time.thread_time() - c1), 1), 'kfp': info.get('prof')}
            if info['floor_deg'] != air['floor']:
                log('floor', k=k, t_kf=tq, deg=info['floor_deg'], prev=air['floor']); print(f"[relloc] parallax floor {info['floor_deg']:g} deg from keyframe {k}", flush=True); air['floor'] = info['floor_deg']
            pose6 = (float(rp[0]), float(rp[1]), yaw, *pb)
            if sending:
                (tx.send_kf(dg, k % 4 == 0) if GR is not None else tx.send(dg)); st['kf_sent'] += 1; LAT.append(now() - tq)
                if TXD is not None:
                    dgb = [bytes(g) for g in dg]
                    TXD.put({'k': k, 't_img': t_img, 'tq': tq, 't_sent': now(), 'wall': time.time(), 'pose': tuple(map(float, pose6)), 'epoch': ep, 'dg': dgb},
                            sum(map(len, dgb)))   # plain floats: a numpy scalar would tie the file to this numpy's major version
                e_ = {'t': tq, 'dg': dg, 'pose': pose6, 'health': info['hl'] / 255.0, 'epoch': ep, 'k': k, 'dec': info.get('dec'), 'A': None, 'lk': threading.Lock()}
                if C['c1']: e_['bits'] = info.get('c1_bits')
                OQ.append(e_)
                if C['event']: PIPE_EV.set()   # the receiver takes the keyframe in at once (else at its next pass, <= 3 ms)
                if C['own_early'] and searching():   # the receiver's side of this keyframe at once: handed to the prep thread (the sender goes on
                    if PREPQ is not None: PREPQ.put((time.monotonic(), lambda e_=e_: own_side(e_)))   # to its next image), or built here when there is none
                    else:
                        try:
                            with torch.cuda.stream(hsE): own_side(e_)
                        except Exception as ex: log('error', where='own_early', err=repr(ex))
            else: st['kf_warm'] += 1; st['kf_ground' if air['t_off'] is None else 'kf_hold'] += 1   # processed, not sent: before the latch / in the hold
            log('own_kf', k=k, t_img=t_img, t_kf=tq, epoch=ep, age=age, pose=pose6, sent=sending, n_dg=len(dg), bytes=sum(len(g) for g in dg), wait_ms=1e3 * (t1 - t0), proc_ms=1e3 * (t2 - t1),
                n_tri=info['n_tri'], n_mem=info['n_mem'], n3=info['n3_packet'], partners=info['n_partners'], health=info['hl'], floor=info['floor_deg'], z=float(pwb[2]), dz=dz, prof=prof,
                t_start=now() - (time.perf_counter() - t0), w_start=time.time() - (time.perf_counter() - t0))

    # ---- receiver thread
    SESSION = random.SystemRandom().getrandbits(32); CAL_DG = cal.encode(C['id'], SESSION); PEER_CAL = {}; PEER_SES = {}; solve_ms = collections.deque(maxlen=200)
    if TXD is not None: TXD.put({'cal': bytes(CAL_DG), 'session': SESSION, 'id': C['id']}, len(CAL_DG))
    if RXD is not None: RXD.put({'rx_dump': 1, 'id': C['id'], 'session': SESSION, 'transport': C['transport'], 't': now(), 'wall': time.time()})
    RXB = []; RXN = [0, time.monotonic()]   # the RX dump's datagrams since its last record: (arrival, source, bytes); their bytes, when that record was
    def rx_dump_put():
        RXD.put({'t': now(), 'wall': time.time(), 'rx': RXB[:]}, RXN[0]); RXB.clear(); RXN[0] = 0; RXN[1] = time.monotonic()
    RXP = collections.defaultdict(collections.Counter)   # per peer: datagrams received, by kind (census rx_peer, with node15's late / dup / stale / bad)
    GR = None; OWNPOS = [(0.0, 0.0, 0.0)]; GSUM = [None]   # GSUM: the graph's summary, made in the receiver thread for the census
    GFORCE = [False]   # event sharing (RELLOC_EVENT_SHARE): a lock made or lost in this pass -> the graph steps in the same pass
    if C['graph']:
        rssi = None
        if C['g_rank'] in ('auto', 'rssi'):
            ifn = C['radio_if'] or GRM.Rssi.detect()
            if ifn: rssi = GRM.Rssi(ifn)
            elif C['g_rank'] == 'rssi': print('[relloc] WARNING: RELLOC_GRAPH_RANK=rssi but no ad-hoc (IBSS) interface: drones ranked by number', flush=True)
        GR = GRM.Graph(C['id'], nd, GRM.Cfg(rank='rssi' if rssi is not None else 'id', path=C['g_path'], loop_m=C['g_loop_cm'] / 100.0, loop_deg=C['g_loop_deg'],
                                            hyst_db=C['g_hyst_db'], thr_dbm=C['g_thr_dbm'], ttl=C['g_ttl'], top=C['g_top'], n_search=C['g_search'],
                                            n_update=C['g_update'], hb_hz=C['hb_hz'], event=C['event'], drop=C['g_drop'],
                                            pair_m=C['conf_cm'] / 100.0, pair_deg=C['conf_deg'],   # two-way check = the pair-mode confirmation limit
                                            **({'merge': True, 'merge_m': (C['g_merge_cm'] / 100.0) or None, 'merge_deg': C['g_merge_deg'] or None,
                                                'merge_age': C['g_merge_age'] / 100.0, 'merge_conf_m': C['g_merge_ccm'] / 100.0, 'merge_conf_deg': C['g_merge_cdeg']} if C['g_merge'] else {})), log, SESSION, rssi)
        log('graph', rank='rssi (' + rssi.ifname + ')' if rssi is not None else 'drone number', mac=rssi.mac.hex() if rssi is not None else None)
        print(f"[relloc] graph mode: drones ranked by {'signal on ' + rssi.ifname if rssi is not None else 'drone number'}, path {C['g_path']}, loop {C['g_loop_cm']:g} cm / {C['g_loop_deg']:g} deg (a failed loop drops by {C['g_drop']}), heartbeat {C['hb_hz']:g} Hz (version {GRM.VER})", flush=True)
        if C['g_merge']:
            print(f"[relloc] graph MERGE mode: transforms from all live locks at once (age {C['g_merge_age']:g} cm/s), a lock beyond {C['g_merge_cm']:g} cm / {C['g_merge_deg']:g} deg of the fit left out "
                  f"(0 = off); no loop test, path and loop settings unused; transform_confirmed = two routes that share no lock, of locks within {C['g_merge_ccm']:g} cm / {C['g_merge_cdeg']:g} deg of the fit"
                  + (' [RELLOC_6DOF=1: the primary transform of an own lock stays that lock\'s 6-DoF estimate, not the merged one]' if C['six'] else ''), flush=True)
    def on_hb(g, t):
        h = GR.on_heartbeat(g, t)
        if h is None: return
        y = h['drone']; RXP[y]['hb'] += 1; o = GR.out.get(y)
        if o is not None:   # the drone's position (its last keyframe, in its own VIO world) mapped by the graph's transform
            q = GRM.x_apply(o['X'], h['pos']); m = PointStamped(); m.header.stamp.sec = int(math.floor(t)); m.header.stamp.nanosec = int((t - math.floor(t)) * 1e9)
            m.header.frame_id = 'global'; m.point.x, m.point.y, m.point.z = (float(v) for v in q); pub_for(y)['position'].publish(m)
    def handle(g, t, addr):
        if GR is not None and GRM.is_hb(g): on_hb(g, t); return
        if CAL.Calib.is_calib(g):
            r = CAL.Calib.decode(g)
            if r is None: st['rx_bad_calib'] += 1; return
            pid, pc, ses = r
            if pid != C['id']: RXP[pid]['cal'] += 1
            if pid == C['id'] or (peers_ok and pid not in peers_ok): return
            if pc.W != cal.W or pc.H != cal.H: st['rx_other_rig'] += 1; return
            if pid in PEER_CAL and PEER_CAL[pid].same(pc) and PEER_SES.get(pid) == ses: return
            if pid in PEER_CAL:   # a new calibration or a restarted peer process: everything known of the peer is dropped
                log('peer_restart' if PEER_SES.get(pid) != ses else 'peer_calib_changed', peer=pid)
                SQ.q = [x for x in SQ.q if x[5] != pid]; heapq.heapify(SQ.q); LAST.pop(pid, None)
                for kk in [kk for kk in HDR if kk[0] == pid]: del HDR[kk]
            PEER_CAL[pid] = pc; PEER_SES[pid] = ses; nd.add_peer(pid, pc.peer_calib(node15)); pub_for(pid); log('peer', peer=pid, addr=f'{addr[0]}:{addr[1]}', lens_terms=pc.has_terms, session=ses); return
        if len(g) < 12 or g[:2] != PC.MAGIC: st['rx_foreign'] += 1; return
        try: drone, kf, cam, ck, nck, has = PC.Codec.peek(g)
        except Exception: st['rx_bad'] += 1; return
        if drone == C['id']: return
        if cam == PC.Codec.BITS_CAM:   # C1 repeated bits of a peer keyframe (kept by the node until the keyframe is decoded); dropped without C1
            RXP[drone]['bits'] += 1; st['rx_bits'] += 1
            if C['c1']: nd.on_bits(g, t)
            return
        RXP[drone]['est' if cam == PC.Codec.EST_CAM else 'kf'] += 1
        if cam == PC.Codec.EST_CAM: nd.on_estimate(g, t); st['rx_est'] += 1; return
        if drone not in nd.peers: st['rx_no_calib'] += 1; return
        if nd.peers[drone].on_datagram(g, t) is not None and has:
            h = PC.Codec.keyframe_header(g)
            if HDR.get((drone, kf)) is None:
                HDR[(drone, kf)] = True; log('peer_kf', peer=drone, kf=kf, t_hdr=h['t'], t_arr=t, epoch=h['epoch'], pose=[h['roll'], h['pitch'], h['yaw'], h['x'], h['y'], h['z']], health=h['health'])
                publish_position(drone, h, t)
                for kk in [kk for kk in HDR if kk[0] == drone and kk[1] < kf - 50]: del HDR[kk]
    NS = collections.Counter()   # pipelined receiver: requests dropped at completion (cond2, peer_changed), solve errors
    def complete(pid, dec, i, rank, t_av, stt, s, ms, extra, own_epoch=None):
        """a finished solve (serial or pipelined): feed the lock rule / maintenance, log, publish, and release the requests the
        nearest-first rule held for this received keyframe."""
        solve_ms.append(ms); st['solves'] += 1
        t2 = now(); p = nd.peers.get(pid)
        if p is None: return
        was = p.lock.locked; nd.feed(pid, s, t2)
        h = dec['hdr']; z = float(nd_z(s)) if s is not None else None
        log('solve', peer=pid, i=int(i), j=int(h['kf']), rank=int(rank), t_own=float(nd.own_t[i]), t_peer=float(h['t']), t_av=t_av, ms=ms, ok=int(stt.get('ok', 0)),
            ninl=stt.get('ninl'), ninl_raw=stt.get('ninl_raw'), amb=stt.get('amb'), sy=stt.get('sy'), st=stt.get('st'), z=z, npairs=stt.get('npairs'),
            v4=None if s is None else [s['v_yaw'], s['v_x'], s['v_y'], s['v_z']], w6=None if s is None else s['w6'], x6=None if s is None else s['x6'],
            p_peer=None if s is None else s['p_peer'], err=stt.get('error'), **extra)
        if not was and p.lock.locked: log('lock', peer=pid, members=[[int(m['i']), int(m['j'])] for m in p.lock.members], e4=p.maint.est, e6=p.m6.est, **({'lock_kind': p.lock.kind} if (C['c1'] or C['solo']) else {}))   # not 'kind': log()'s event name
        if was and not p.lock.locked: log('withdraw', peer=pid)
        if was != p.lock.locked and GR is not None: GFORCE[0] = True
        publish(pid, t2)
        rel = nd.r1_done(pid, dec, i, stt, own_epoch)
        if rel: SQ.push_jobs(t2, rel); log('nearest_release', peer=pid, j=int(h['kf']), own=[int(x[2]) for x in rel])
    PREPQ = None
    if C['prep'] and PIPE is not None:
        import queue as _q
        PREPQ = _q.Queue(); sPrep = torch.cuda.Stream(priority=PIPE.prio)
        def prep_loop():   # RELLOC_PREP: the solves' inputs (side A per own keyframe, side B per received keyframe) built ahead of the P stage
            torch.cuda.set_stream(sPrep); tname('rl-prep')
            while not stop.is_set():
                try: fn = PREPQ.get(timeout=0.2)
                except _q.Empty: continue
                if isinstance(fn, tuple):
                    t_q, fn = fn
                    if time.monotonic() - t_q > 0.5: st['prep_skipped'] += 1; continue
                try: fn()
                except Exception as ex: log('error', where='prep', err=repr(ex))
        threading.Thread(target=prep_loop, name='relloc-prep', daemon=True).start()
    def submit(it, t):
        t_av, pid, dec, i, rank = it; p = nd.peers[pid]
        job = {}
        def mk(dec=dec, i=i, p=p):   # P stage (its own thread and stream): side A of own keyframe i (cached) and side B of the received one
            ta = time.perf_counter(); o = own(i); tb = time.perf_counter(); B = side_b(dec, p); job['pa_ms'] = round(1e3 * (tb - ta), 2); job['pb_ms'] = round(1e3 * (time.perf_counter() - tb), 2)
            with OL: e_ = OWN.get(i)
            job['pfa'] = e_.get('pf') if e_ else None; job['pfb'] = dec.get('_pf')
            return o[0], o[1], o[2], B
        job.update({'mk': mk, 'rig': p.rig, 'fx': nd._fx(p), 'pid': pid, 'dec': dec, 'i': i, 'rank': rank, 't_av': t_av, 'peer': p, 'own_epoch': nd.own_epoch, 't_pop': t,
                     'inflight': PIPE.in_flight() + 1, 't_sub': time.perf_counter()})
        PIPE.submit(job)
    def complete_job(job):
        pid, dec, i, rank = job['pid'], job['dec'], job['i'], job['rank']; p = nd.peers.get(pid); j = int(dec['hdr']['kf'])
        ms = 1e3 * (job['c1'] - job['s0']) if 's0' in job else 0.0
        extra = {'pipe': {'p_ms': round(1e3 * (job['p1'] - job['s0']), 2), 'g_ms': round(1e3 * (job['g1'] - job['p1']), 2), 'c_wait_ms': round(1e3 * (job['c0'] - job['g1']), 2),
                          'c_ms': round(1e3 * (job['c1'] - job['c0']), 2), 'cw_ms': round(1e3 * job['cw'], 2) if 'cw' in job else None, 'inflight': job.get('inflight'),
                          'wait_ms': round(1e3 * (job['s0'] - job['t_sub']), 2) if 't_sub' in job else None, 'pa_ms': job.get('pa_ms'), 'pb_ms': job.get('pb_ms'), 'pfa': job.get('pfa'), 'pfb': job.get('pfb'),
                          'cpu': [round(1e3 * job.get(k_, 0.0), 1) for k_ in ('cpu_p', 'cpu_g', 'cpu_c')]}} if 's0' in job else {}
        if 'check' in job: log('pipe_check', peer=pid, i=int(i), j=j, **job['check'])
        if p is None or p is not job['peer']: NS['peer_changed'] += 1; log('solve_drop', peer=pid, i=int(i), j=j, reason='peer_changed'); return
        if rank > 0 and p.lock.locked: NS['cond2'] += 1; log('solve_drop', peer=pid, i=int(i), j=j, reason='cond2'); return   # as the serial pop would have skipped it
        if 'err' in job:
            err = job['err'].strip().splitlines()[-1][:300] if job['err'].strip() else 'error'; NS['solve_error'] += 1
            p.events.append((None, 'solve_error', err)); stt, s = {'ok': 0, 'error': err}, None; log('error', where='solve', err=job['err'][-1500:])
        else: stt, s = nd.finish_solve(pid, dec, i, job['st'], job['t_i'], job['pose_i'], job['own_epoch'])
        complete(pid, dec, i, rank, job['t_av'], stt, s, ms, extra, job['own_epoch'])
    def receiver_loop():
        tname('rl-recv'); T = {'est': 0.0, 'cal': -1e9, 'stat': 0.0}; nerr = 0
        while not stop.is_set():
            try: busy = receiver_step(T)
            except Exception as ex:   # one bad datagram, keyframe or solve must not stop the receiver
                nerr += 1; st['rx_error'] += 1; busy = False
                if nerr <= 20 or nerr % 100 == 0:
                    import traceback; log('error', where='receiver', err=repr(ex), tb=traceback.format_exc()[-1500:], n=nerr)
            if not busy:
                if PIPE is None: time.sleep(0.003)
                elif EVLOOP:
                    # RELLOC_EVENT_LOOP: sleep until something happens (a datagram, an own keyframe, a pipeline stage: each sets the event)
                    # or the next timed duty: the graph step (50 ms), or 3 ms while a received keyframe is incomplete (its deadline)
                    w = 0.003 if any(p_.kf for p_ in nd.peers.values()) else max(0.001, min(0.05, T.get('graph', -1e9) + 0.05 - now(), GR.t_hb + 1.0 / C['hb_hz'] - now())) if GR is not None else 0.02
                    PIPE.ev.wait(w); PIPE.ev.clear()
                else: PIPE.ev.wait(0.003); PIPE.ev.clear()   # wakes at once when a stage hands a job on
        if RXD is not None and RXB: rx_dump_put()   # the datagrams of the last second
    def graph_step(T, t):
        """the graph's step (own edges, loops, jobs, outputs, heartbeat): every 50 ms, and at once when a lock was made or lost or a
        heartbeat changed the graph (RELLOC_EVENT_SHARE)."""
        if GR is not None and (t - T.get('graph', -1e9) >= 0.05 or GR.hb_now or (C['event'] and (GFORCE[0] or GR.dirty or t - GR.t_hb >= 1.0 / C['hb_hz']))):
            if C['event'] and (GFORCE[0] or GR.dirty): t = now()   # after the solves / heartbeats handled in this pass
            GFORCE[0] = False; T['graph'] = t
            try: hb, wants, changed = GR.step(t, OWNPOS[0], nd.own_epoch)
            except Exception:
                GR.t_hb = max(GR.t_hb, t); raise   # a step that fails before its heartbeat is tried again at the next heartbeat time, not on every pass
            if hb is not None: tx.send([hb])
            if wants is not None: tx.set_wants(wants)
            for y in changed: publish_graph(y, t)
            if t - T.get('gconf', -1e9) >= 0.2:   # transform_confirmed at 5 Hz while the path is all checked, as pair mode does while confirmed
                T['gconf'] = t
                for y, o in GR.out.items():
                    if o['checked'] and y not in changed: pub_for(y)['transform_confirmed'].publish(tf_msg(y, Rz(o['X'][0]), np.array(o['X'][1:4]), t))
    def receiver_step(T):
        if True:
            t = now(); busy = False
            if t < T.get('_t', t) - 1.0:   # the clock stepped back (RELLOC_CLOCK_FILE read on a board whose clock is ahead of the recording): timers start over
                T.update(est=0.0, cal=-1e9, stat=0.0, graph=-1e9); log('clock_step_back', by=T['_t'] - t); GLOG.clear()
                if GR is not None: GR.t_hb = -1e18
            T['_t'] = t
            if LAT: nd.lat_min = max(0.02, min(list(LAT)))   # node15's clock offset assumes this minimum packet latency: the own sender's
            if nd.set_own_epoch(t, vb.epoch): log('own_epoch', epoch=vb.epoch)   # the epoch of the own packet headers
            if t - T['cal'] >= 1.0: tx.send([CAL_DG]); T['cal'] = t
            if C['event'] and PIPE is not None and ready_rx.is_set():   # finished solves first (a lock is not held behind this pass's decodes)
                while PIPE.done: complete_job(PIPE.done.popleft()); busy = True
                if GFORCE[0]: graph_step(T, t)
            n = 0
            while not tx.q.empty() and n < 2000:
                g, ta, addr = tx.q.get_nowait()
                if RXD is not None: b_ = bytes(g); RXB.append((ta, addr, b_)); RXN[0] += len(b_)   # before handle(): kept even if it fails
                handle(g, ta, addr); n += 1
            if RXD is not None and RXB and time.monotonic() - RXN[1] >= 1.0: rx_dump_put()
            if C['event'] and GR is not None and GR.dirty: graph_step(T, t)
            while OQ:
                e = OQ.popleft(); OWNPOS[0] = tuple(float(v) for v in e['pose'][3:6])
                if e['epoch'] != nd.own_epoch: st['own_kf_old_epoch'] += 1; continue
                e.setdefault('A', None); e.setdefault('lk', threading.Lock())
                i, jobs = nd.add_own_keyframe(e['t'], t)
                with OL:
                    OWN[i] = e
                    for k in [k for k in OWN if k < i - 60]: del OWN[k]
                if PREPQ is not None and not C['own_early'] and searching(): PREPQ.put((time.monotonic(), lambda i=i: own(i)))
                SQ.push_jobs(t, jobs); busy = True
            for pid, p in list(nd.peers.items()):
                for kf in list(p.kf):
                    if nd.keyframe_ready(pid, kf, t):
                        dec, cand = nd.requests(pid, kf)
                        if PREPQ is not None and dec is not None and dec.get('cams') and dec.get('hdr') is not None and 'tp' in dec:
                            dec['_lk'] = threading.Lock(); dec['_B'] = None; PREPQ.put((time.monotonic(), lambda dec=dec, p_=p: side_b(dec, p_)))
                        if dec is not None and cand: SQ.push(t, pid, dec, cand)
                        busy = True
            if ready_rx.is_set():
                if PIPE is None:   # serial receiver (RELLOC_PIPELINE=0): one solve at a time in this thread
                    it = SQ.pop_r()
                    while it is not None and t - it[0] > C['max_queue_s']: st['solve_stale'] += 1; it = SQ.pop_r()
                    if it is not None:
                        t_av, pid, dec, i, rank = it; t0 = time.perf_counter(); stt, s = nd.solve_pair(pid, dec, i); dt = time.perf_counter() - t0
                        complete(pid, dec, i, rank, t_av, stt, s, dt * 1e3, {}); busy = True
                else:              # pipelined: results in pop order first, then pop while the P stage is free and fewer than NFLIGHT are in flight
                    while PIPE.done: complete_job(PIPE.done.popleft()); busy = True
                    while PIPE.first_free() and PIPE.in_flight() < C['nflight']:
                        it = SQ.pop_r()
                        while it is not None and t - it[0] > C['max_queue_s']: st['solve_stale'] += 1; it = SQ.pop_r()
                        if it is None: break
                        submit(it, t); busy = True
            graph_step(T, t)
            if t - T['est'] >= 0.2:
                m = nd.estimate_messages(t)   # graph mode: none (no pair protocol; the heartbeats carry the locks)
                if m: tx.send(m)
                T['est'] = t
                for pid in list(nd.peers): publish(pid, t)
            if t - T['stat'] >= 1.0:
                T['stat'] = t; out = {}
                for pid in list(nd.peers):
                    s = nd.state(pid); out[str(pid)] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items() if k not in ('e6',)}
                    if s['e6'] is not None: out[str(pid)]['tilt6_deg'] = SIX.tilt_deg(s['e6'])
                msg = {'drone': C['id'], 't': t, 'primary': '6dof' if C['six'] else '4dof', 'peers': out}
                if GR is not None: msg['graph'] = GSUM[0] = GR.summary(t)
                pub_status.publish(String(data=json.dumps(msg, default=float)))
            return busy
    def nd_z(s):
        import rule15
        return rule15.zmargin(s)

    def link_counts():   # transport counters (udp_rx ... or ros2_rx ... plus the ROS 2 stats) and per peer: datagrams received by kind, node15's drops
        out = {f"{C['transport']}_{k}": getattr(tx, f'n_{k}') for k in ('rx', 'tx', 'drop', 'err')}
        if C['transport'] == 'ros2': out['ros2'] = tx.stats()
        out['rx_peer'] = {str(pid): {**c, **({'late': p.n_late, 'dup': p.n_dup, 'stale': p.n_stale, 'bad': p.n_bad} if p is not None else {})}
                          for pid, c, p in ((pid, dict(c), nd.peers.get(pid)) for pid, c in sorted(list(RXP.items())))}
        return out
    def census():
        tname('rl-cens')
        while not stop.wait(5.0):
            try: census_once()
            except Exception as ex: log('error', where='census', err=repr(ex))
    def census_once():
        if True:
            tm = np.array(list(tim)) if tim else np.zeros((0, 2))
            msg = {'vio_poses': st['vio_poses'], 'imu': st['imu'], 'gyro_attitudes': vb.n_gyro, 'slerp_attitudes': vb.n_slerp, 'gyro_bias': [round(float(x), 5) for x in vb.bias], 'images': [st[f'img{c}'] for c in range(cal.ncam)], 'kf_sent': st['kf_sent'], 'kf_warm': st['kf_warm'], 'kf_ground': st['kf_ground'],
                   'kf_hold': st['kf_hold'], 'kf_no_pose': st['kf_no_pose'], 'img_incomplete': st['img_incomplete'], 'kf_dropped_busy': st['kf_dropped_busy'], 'kf_error': st['kf_error'],
                   'sender_wait_ms_med': float(np.median(tm[:, 0]) * 1e3) if len(tm) else None, 'sender_ms_med': float(np.median(tm[:, 1]) * 1e3) if len(tm) else None,
                   **link_counts(), 'rx_no_calib': st['rx_no_calib'], 'solves': st['solves'], 'solve_stale': st['solve_stale'],
                   'solve_ms_med': float(np.median(list(solve_ms))) if solve_ms else None, 'queue': len(SQ.q), 'lat_min_s': nd.lat_min, 'own_epoch': nd.own_epoch,
                   'rx_error': st['rx_error'], 'takeoff': air['t_off'] is not None, 'floor_deg': air['floor'], 'peers': {str(p): nd.state(p)['status'] for p in list(nd.peers)},
                   'nearest_first': dict(nd.n_r1) if C['nearest'] else None, 'ray_lut': dict(LUTN) if C['ray_lut'] else None, 'fast_side': dict(FSC) if C['fast_side'] else None, 'fast_dec': dict(node15.DEC_CHK) if node15.FAST_DEC else None, 'imu_raw': [st['imu_raw_checked'], st['imu_raw_diff']] if C['imu_raw'] else None, 'intake': [st['intake'], st['intake_err']] if ros_in is not None else None, 'prep_skipped': st['prep_skipped'] if C['prep'] else None, 'fast_g': dict(RX.LGG.CHK) if os.environ.get('LG_FAST_OUT') == '1' else None,
                   'pipeline': ({'in_flight': PIPE.in_flight(), 'submitted': PIPE.n_sub, 'done': PIPE.n_done, 'drops': dict(NS), 'c_worker_alive': PIPE.cw.alive() if PIPE.cw is not None else None,
                                 **({'checked': PIPE.n_check, 'differ': PIPE.n_diff} if PIPE.check else {})}
                                if PIPE is not None else None), 'dumps': dump_stats()}
            gs = GSUM[0]
            if gs is not None: msg['graph'] = {k: gs[k] for k in ('top', 'search', 'update', 'graph', 'edges_live', 'own_edges', 'signal_dbm', 'counts')}
            print('[relloc] census ' + json.dumps(msg, default=float), flush=True); log('census', **msg)
    ths = [threading.Thread(target=f, name=n, daemon=True) for f, n in ((sender_loop, 'relloc-sender'), (receiver_loop, 'relloc-receiver'), (census, 'relloc-census'))
           + (((intake_loop, 'relloc-intake'),) if ros_in is not None else ())]
    for th in ths: th.start()
    def _stop(*_):
        stop.set()
    signal.signal(signal.SIGTERM, _stop)
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    ex = SingleThreadedExecutor(); ex.add_node(ros)
    try:
        while rclpy.ok() and not stop.is_set(): ex.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    stop.set(); [th.join(timeout=2.0) for th in ths]
    if XP_MODE:
        try: XT.close()
        except Exception: pass
    if PIPE is not None:
        try: PIPE.close()
        except Exception: pass
    try: lc = link_counts()
    except Exception: lc = {}
    if GR is not None and GR.rssi is not None: GR.rssi.close()
    tx.close()
    for d in (TXD, RXD):
        if d is not None: d.close()
    try: log('stop', **dict(st), link=lc, dumps=dump_stats())
    except Exception: pass
    LOG.close()
    try:
        if ros_in is not None: ros_in.destroy_node()
    except Exception: pass
    try: ros.destroy_node(); rclpy.shutdown()
    except Exception: pass


if __name__ == '__main__':
    main()
