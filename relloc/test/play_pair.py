#!/usr/bin/env python3
"""Play two or more drones' recordings at once, in real time, as the live node would see them: per drone its four camera topics (the
recorded CompressedImage messages, original header stamps), its VIO pose (geometry_msgs/PoseWithCovarianceStamped, as run_online_msckf's
poseimu, from a TUM trajectory file of the estimator: 't x y z qx qy qz qw', IMU pose in the VIO world) and its PX4 IMU (the recorded
px4_msgs/SensorCombined of the drone's bag), all under /<ns>/..., plus /clock (start the nodes with RELLOC_SIM_TIME=1).
Nothing is written to disk. The recordings are read straight from their mcap files (no merged bag).
  /<ns>/cam<c>/compressed   only the image sets the node keeps (>= 0.199 s after the last kept set, the node's own rule), unless --all-frames
  /<ns>/poseimu             each pose published `--pose-latency` s after its stamp (the estimator's pose leaves 47-80 ms after its images);
                            stamp = trajectory time + toff (the estimator stamps IMU time = camera time + t_d)
  /<ns>/fmu/out/sensor_combined   at its log time; --imu-stamp log writes the log time into the payload timestamp (the clock relloc2's
                            md.VioTraj integrated the gyro on for the June recordings), payload keeps the recorded stamp
usage: python3 play_pair.py --drone ns=nxt3,mcap=/path/cams.mcap,traj=/path/vio.tum,bag=/path/bag.mcap[,toff=S] [--drone ...] [--start S]
       [--duration S] [--rate 1.0] [--pose-latency 0.05] [--imu-stamp payload|log] [--cams '/oak.../CAM_A/compressed,...'] [--all-frames]
--start / --duration: seconds after the first image of the earliest drone."""
import argparse, heapq, time, sys, struct
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseWithCovarianceStamped
from px4_msgs.msg import SensorCombined
from rosgraph_msgs.msg import Clock
from mcap.reader import make_reader

ap = argparse.ArgumentParser()
ap.add_argument('--drone', action='append', required=True); ap.add_argument('--start', type=float, default=0.0); ap.add_argument('--duration', type=float, default=0.0)
ap.add_argument('--rate', type=float, default=1.0); ap.add_argument('--pose-latency', type=float, default=0.05); ap.add_argument('--all-frames', action='store_true')
ap.add_argument('--imu-stamp', default='payload', choices=['payload', 'log']); ap.add_argument('--imu-topic', default='/fmu/out/sensor_combined')
ap.add_argument('--cams', default=','.join(f'/oak_ffc_4p_driver_node/CAM_{x}/compressed' for x in 'ABCD'))
# latency tests (review24/latency): --stamp-log FILE writes, per drone and published image set, its header stamp and the system time
# camera 0's image was handed to the publisher; --ghost id=6,dump=FILE[,domain=82][,delay=S][,mode=pair] plays a recorded drone's packets
# (the node's RELLOC_TX_DUMP file) at their recorded send times + delay: a drone that sends and never answers. On the graph-mode topics
# with its calibration (1 Hz) and a heartbeat without locks (10 Hz); or, mode=pair, for nodes in pair mode (RELLOC_GRAPH=0): calibration
# and keyframes on the one topic /relloc/dg/d<id>, no heartbeat and no estimate message (the listening node's lock stays unconfirmed).
ap.add_argument('--stamp-log', default=''); ap.add_argument('--ghost', action='append', default=[])
# --clock-file FILE: at the first event, write (data time - system time) there: nodes started with RELLOC_CLOCK_FILE=FILE then run on the
# system clock + that offset (as in flight: no /clock steps); /clock is then published at 20 Hz only (--clock-hz)
ap.add_argument('--clock-file', default=''); ap.add_argument('--clock-hz', type=float, default=0.0)
A = ap.parse_args(); CAMS = A.cams.split(',')
D = [dict(kv.split('=', 1) for kv in d.split(',')) for d in A.drone]

def images(k, d):
    f = open(d['mcap'], 'rb'); r = make_reader(f)
    for sch, ch, m in r.iter_messages(topics=CAMS, log_time_order=True):
        yield (m.log_time * 1e-9, 1, k, CAMS.index(ch.topic), m.data)

def poses(k, d):
    T = np.loadtxt(d['traj'], comments='#'); toff = float(d.get('toff', 0.0))
    for row in T: yield (row[0] + toff + A.pose_latency, 0, k, row[0] + toff, row[1:8])

def imu(k, d):
    if 'bag' not in d: return
    f = open(d['bag'], 'rb'); r = make_reader(f)
    for sch, ch, m in r.iter_messages(topics=[A.imu_topic], log_time_order=True): yield (m.log_time * 1e-9, 2, k, m.log_time, m.data)

GH = []
if A.ghost:
    import pickle, os, array
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from live import graph as GRM
    from std_msgs.msg import UInt8MultiArray
    for g in A.ghost:
        kv = dict(x.split('=', 1) for x in g.split(',')); recs = []; cal = None
        with open(kv['dump'], 'rb') as f:
            while True:
                try: r = pickle.load(f)
                except EOFError: break
                if 'cal' in r: cal = r
                else: recs.append(r)
        assert cal is not None and recs, f"ghost dump {kv['dump']}: no calibration record or no keyframe"
        assert int(cal.get('id', kv['id'])) == int(kv['id']), f"ghost id={kv['id']} but the dump is drone {cal.get('id')}'s"
        GH.append({'id': int(kv['id']), 'domain': int(kv.get('domain', 82)), 'delay': float(kv.get('delay', 0.0)), 'cal': cal, 'recs': recs, 'pos': (0.0, 0.0, 0.0), 'epoch': 0, 'n': 0, 'pair': kv.get('mode', 'graph') == 'pair'})

def ghost_events(k, g):
    for r in g['recs']: yield (r['t_sent'] + g['delay'], 3, k, 'kf', r)

rclpy.init(); node = rclpy.create_node('relloc_play')
for g in GH:
    ctx = rclpy.Context(); rclpy.init(context=ctx, domain_id=g['domain']); g['ctx'] = ctx; gn = rclpy.create_node(f"relloc_ghost_{g['id']}", context=ctx, use_global_arguments=False, enable_rosout=False, start_parameter_services=False); g['node'] = gn
    gq = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=128)
    g['msg'] = UInt8MultiArray(); g['t_hb'] = -1e18; g['t_cal'] = -1e18
    if g['pair']: g['ctl'] = g['kf4'] = g['kf1'] = gn.create_publisher(UInt8MultiArray, f"/relloc/dg/d{g['id']}", gq)   # pair mode: one topic for everything
    else:
        g['ctl'] = gn.create_publisher(UInt8MultiArray, f"/relloc/ctl/d{g['id']}", gq); g['kf4'] = gn.create_publisher(UInt8MultiArray, f"/relloc/kf4/d{g['id']}", gq)
        g['kf1'] = gn.create_publisher(UInt8MultiArray, f"/relloc/kf1/d{g['id']}", gq)
def ghost_tick(t):
    for g in GH:
        m = g['msg']
        if t - g['t_cal'] >= 1.0: m.data = array.array('B', g['cal']['cal']); g['ctl'].publish(m); g['t_cal'] = t
        if not g['pair'] and t - g['t_hb'] >= 0.1:
            m.data = array.array('B', GRM.encode_hb(g['id'], g['epoch'], g['cal']['session'], t, g['pos'], b'\0' * 6, [], [], [], [])); g['ctl'].publish(m); g['t_hb'] = t
SLOG = []
q = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
pc = node.create_publisher(Clock, '/clock', 10)
P = [{'cam': [node.create_publisher(CompressedImage, f"/{d['ns']}/cam{c}/compressed", q) for c in range(len(CAMS))], 'pose': node.create_publisher(PoseWithCovarianceStamped, f"/{d['ns']}/poseimu", q),
      'imu': node.create_publisher(SensorCombined, f"/{d['ns']}{A.imu_topic}", QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=200))} for d in D]
streams = [images(k, d) for k, d in enumerate(D)] + [poses(k, d) for k, d in enumerate(D)] + [imu(k, d) for k, d in enumerate(D)] + [ghost_events(k, g) for k, g in enumerate(GH)]
first = None; w0 = None; keep = [dict() for _ in D]; last = [-1e18] * len(D); n = [[0, 0, 0] for _ in D]; t_last_clock = -1.0
for ev in heapq.merge(*streams, key=lambda e: (e[0], e[1])):
    t = ev[0]
    if ev[1] == 1 and first is None: first = t
    if first is None: continue
    if t < first + A.start: continue
    if A.duration > 0 and t > first + A.start + A.duration: break
    if w0 is None:
        w0 = time.perf_counter() - (t - first - A.start) / A.rate
        if A.clock_file:
            with open(A.clock_file + '.tmp', 'w') as f_: f_.write(f'{t - time.time():.6f}\n')
            import os as _os; _os.replace(A.clock_file + '.tmp', A.clock_file)
    dt = w0 + (t - first - A.start) / A.rate - time.perf_counter()
    if dt > 0: time.sleep(dt)
    if t - t_last_clock >= (1.0 / A.clock_hz if A.clock_hz > 0 else (0.05 if A.clock_file else 0.005)):
        c = Clock(); c.clock.sec = int(t); c.clock.nanosec = int((t - int(t)) * 1e9); pc.publish(c); t_last_clock = t
    k = ev[2]
    if GH: ghost_tick(t)
    if ev[1] == 3:   # a ghost's keyframe: its datagrams on the 4-Hz topic, every 4th keyframe on the 1-Hz topic too (as transport.send_kf)
        g = GH[k]; r = ev[4]; m = g['msg']
        for pub in ((g['kf4'],) if g['pair'] else (g['kf4'], g['kf1']) if r['k'] % 4 == 0 else (g['kf4'],)):
            for dgm in r['dg']: m.data = array.array('B', dgm); pub.publish(m)
        g['pos'] = tuple(float(v) for v in r['pose'][3:6]); g['epoch'] = int(r['epoch']); g['n'] += 1; continue
    if ev[1] == 0:
        ts, v = ev[3], ev[4]; m = PoseWithCovarianceStamped(); ns_ = int(round(ts * 1e9)); m.header.stamp.sec = ns_ // 1_000_000_000; m.header.stamp.nanosec = ns_ % 1_000_000_000
        m.header.frame_id = 'global'; m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = (float(x) for x in v[:3])
        m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = (float(x) for x in v[3:7])
        P[k]['pose'].publish(m); n[k][1] += 1; continue
    if ev[1] == 2:
        m = deserialize_message(ev[4], SensorCombined)
        if A.imu_stamp == 'log': m.timestamp = int(ev[3] // 1000)
        P[k]['imu'].publish(m); n[k][2] += 1; continue
    c = ev[3]; raw = bytes(ev[4])   # published as recorded (serialized); the stamp read from the CDR header
    if raw[:2] == b'\x00\x01': sec, nsec = struct.unpack_from('<iI', raw, 4)
    else: h = deserialize_message(raw, CompressedImage).header.stamp; sec, nsec = h.sec, h.nanosec
    ts = sec * 1_000_000_000 + nsec
    if not A.all_frames:
        if ts not in keep[k]:
            keep[k][ts] = (ts - last[k]) * 1e-9 >= 0.2 - 1e-3
            if keep[k][ts]: last[k] = ts
            for s in [s for s in keep[k] if s < ts - 2_000_000_000]: del keep[k][s]
        if not keep[k][ts]: continue
    if A.stamp_log and c == 0: SLOG.append((k, ts, time.time()))   # time.time(): the clock of the node's log ('wall')
    P[k]['cam'][c].publish(raw); n[k][0] += 1
print({d['ns']: {'images': n[k][0], 'poses': n[k][1], 'imu': n[k][2]} for k, d in enumerate(D)}, {f"ghost{g['id']}": g['n'] for g in GH}, flush=True)
if A.stamp_log:
    with open(A.stamp_log, 'w') as f:
        for k, ts, w in SLOG: f.write(f"{D[k]['ns']} {ts} {w:.6f}\n")
node.destroy_node(); rclpy.shutdown()
