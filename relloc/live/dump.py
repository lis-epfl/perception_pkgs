"""The node's dump files: what it sends (RELLOC_TX_DUMP) and what it receives (RELLOC_RX_DUMP), each a stream of pickled records
written by a thread of its own, so that the sender and the receiver never wait for the disk.

  Writer(path, what)  creates the file (one of that name already there is kept: the new one gets the time appended) and writes every
                      record handed to put(), in order, flushing after each burst. When the disk falls more than max_bytes of records
                      behind, put() drops new records (counted in n_drop) instead of waiting; an error writing the file ends the dump
                      (err), never the node. close() writes what is queued and closes the file.
  read(path)          (records, truncated): every complete record in order; truncated when the file ends inside a record (a crash or a
                      power loss). A record that cannot be rebuilt here for another reason raises. Records are pickles of plain Python
                      values (no numpy): read only dumps of your own nodes.

TX dump (test/play_pair.py --ghost plays one): {'cal': the calibration datagram, 'session', 'id'} once at the start, then per sent keyframe
  {'k', 't_img', 'tq', 't_sent', 'wall', 'pose', 'epoch', 'dg': [datagram bytes]}.
RX dump: {'rx_dump': 1 (the format), 'id', 'session', 'transport', 't', 'wall'} once at the start, then about once a second
  {'t', 'wall', 'rx': [(t_arr, src, datagram bytes), ...]}: every datagram the transport delivered since the record before, in arrival
  order; t_arr = its arrival on the node's clock (the clock of the log's 't' and of the TX dump's 't_sent'), src = ('ros2', topic), or
  the sender's (ip, port) with RELLOC_TRANSPORT=udp. Heartbeats and calibrations are datagrams too: the RX dump holds every peer's.
"""
import collections
import os
import pickle
import threading
import time


def _create(path):
    """(path, file) of a new file: path itself, or path with the time (and a number) appended when a file of that name exists."""
    root, ext = os.path.splitext(path); cand = path; i = 0
    while True:
        try: return cand, open(cand, 'xb')
        except FileExistsError:
            i += 1; cand = f"{root}_{time.strftime('%Y%m%d_%H%M%S')}{'' if i == 1 else f'_{i}'}{ext}"


class Writer:
    def __init__(self, path, what, max_bytes=64 << 20):
        self.path, self.f = _create(path)
        self.what = what; self.max_bytes = int(max_bytes)
        self.q = collections.deque(); self.qbytes = 0; self.lk = threading.Lock(); self.ev = threading.Event()
        self.n = 0; self.n_drop = 0; self.size = 0; self.err = None; self._end = False
        self.th = threading.Thread(target=self._run, name=f'relloc-{what}', daemon=True); self.th.start()

    def put(self, rec, nbytes=0):
        """hands a record to the writer thread without waiting. False when it was dropped: the disk is more than max_bytes behind (a
        record alone is always taken), or the dump has ended."""
        with self.lk:
            if self.err is not None or self._end or (self.q and self.qbytes + nbytes > self.max_bytes):
                self.n_drop += 1; return False
            self.q.append((rec, nbytes)); self.qbytes += nbytes
        self.ev.set(); return True

    def _run(self):
        try:
            import ctypes; ctypes.CDLL(None).prctl(15, f'rl-{self.what}'.encode()[:15], 0, 0, 0)   # the thread's name for top -H
        except Exception: pass
        while True:
            self.ev.wait(0.5); self.ev.clear()
            while True:
                with self.lk:
                    if not self.q: break
                    rec, nb = self.q.popleft(); self.qbytes -= nb
                try: pickle.dump(rec, self.f, protocol=4); self.n += 1
                except Exception as ex: self._fail(ex); return
            try: self.f.flush(); self.size = self.f.tell()
            except Exception as ex: self._fail(ex); return
            with self.lk:
                if self._end and not self.q: break
        try: self.f.close()
        except Exception: pass

    def _fail(self, ex):
        with self.lk:
            self.err = repr(ex); self.n_drop += len(self.q); self.q.clear(); self.qbytes = 0
        try: self.f.close()
        except Exception: pass

    def close(self, timeout=5.0):
        """writes what is queued and closes the file; waits at most timeout s (a stalled disk then loses the rest). True when done."""
        with self.lk: self._end = True
        self.ev.set(); self.th.join(timeout)
        return not self.th.is_alive()

    def stats(self):
        return {'file': os.path.basename(self.path), 'records': self.n, 'dropped': self.n_drop, 'queued': len(self.q), 'bytes': self.size,
                'error': self.err}


def read(path):
    """(records, truncated) of a dump file."""
    out = []; size = os.path.getsize(path)
    with open(path, 'rb') as f:
        while f.tell() < size:
            try: out.append(pickle.load(f))
            except (EOFError, pickle.UnpicklingError): return out, True   # what a cut or a zero-filled tail raises
    return out, False
