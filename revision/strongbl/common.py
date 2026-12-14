"""Shared context and exact replication of the benchmark conventions.

Everything here mirrors scripts/06_benchmark.py::work so that the colony runs of
this experiment are the same runs as in results/benchmark.csv (same instance,
tensors, residual, seed and budget).  Nothing in lgaco/ is changed.
"""
from __future__ import annotations

import os
import platform
import sys

import numpy as np

REV_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REV_DIR not in sys.path:
    sys.path.insert(0, REV_DIR)

from lgaco import config as C  # noqa: E402

OUT_DIR = os.path.join(REV_DIR, "results_strongbl")
POLICY_SEED = 0
CHECK = (1, 2, 5, 10, 25, 50, 100)   # identical to 06_benchmark (affects nothing but snapshots)

# colony methods of the benchmark that are re-run here:
#   name -> (class_aware, learned)
COLONY = {
    "TD-ACO": (False, False),
    "TD-ACO-CA": (True, False),
    "LG-ACO": (False, True),
}


def single_thread():
    """Pin numerical libraries to one thread (as the benchmark workers)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


class Context:
    """Network, forecast/realised speed windows, embedding and the trained policy."""

    def __init__(self):
        from lgaco.network import load_network
        from lgaco.policy import load_policy
        self.net = load_network()
        self.W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
        emb = np.load(os.path.join(C.CACHE_DIR, "embedding.npz"))
        self.z = emb["z"]
        self.policy, _ = load_policy(os.path.join(C.CACHE_DIR, f"policy_gnn_s{POLICY_SEED}.pt"))

    def test_instance(self, day, period, n, iseed):
        """Instance, TCFMu planning tensors, realised edge speeds and free-flow edge speeds
        exactly as in 06_benchmark.work."""
        from lgaco.instance import build_tensors, make_instance
        inst = make_instance(self.net, day, period, n, D=4, seed=iseed)
        key = f"{day}_{period}"
        ve_real = self.net.edge_speed(self.W["oracle_" + key]).tolist()
        vff_e = self.net.edge_speed(self.W["vff_" + key][:, None])[:, 0]
        ten = build_tensors(self.net, inst, self.W[f"tcfmu_{key}"], time_dependent=True)
        return inst, ten, ve_real, vff_e

    def planner(self, inst, ten, method, with_cpu=False):
        """Planner of a colony method; returns (planner, inference seconds) or, with with_cpu,
        (planner, inference wall seconds, inference CPU seconds).  Only the network inference is
        timed (planner construction is common to all colony methods and is not counted)."""
        import time
        from lgaco.aco import Planner
        from lgaco.policy import residual_for
        class_aware, learned = COLONY[method]
        pl = Planner(inst, ten, class_aware=class_aware)
        t_inf = c_inf = 0.0
        if learned:
            t0, c0 = time.perf_counter(), time.process_time()
            k = C.LG_STRENGTH
            fcc, fst, fen = (k * x for x in residual_for(self.policy, pl, self.z))
            pl.set_residual((fcc, fst, fen))
            t_inf, c_inf = time.perf_counter() - t0, time.process_time() - c0
        return (pl, t_inf, c_inf) if with_cpu else (pl, t_inf)


# ---- CPU pinning.  The i7-1250U is a hybrid CPU: logical CPUs 0-3 are the two hyper-threaded
# performance cores, 4-11 are efficiency cores (about half the speed; measured in the pilot).
# Unpinned processes migrate between core types, so CPU time is not a stable measure of work.
# Every timed worker of this experiment is therefore pinned to its own efficiency core.
WORKER_CORES = (8, 9, 10, 11)


def _pin_from_queue(q):
    import psutil
    core = q.get()
    psutil.Process().cpu_affinity([core])
    os.environ["STRONGBL_CORE"] = str(core)


def pinned_map(fn, tasks, n_jobs=4):
    """[fn(*t) for t in tasks] in n_jobs worker processes, each pinned to its own core of WORKER_CORES.
    Order of results = order of tasks."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    n_jobs = min(n_jobs, len(WORKER_CORES))
    mgr = mp.Manager()
    q = mgr.Queue()
    for c in WORKER_CORES[:n_jobs]:
        q.put(c)
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_pin_from_queue, initargs=(q,)) as ex:
        futs = [ex.submit(fn, *t) for t in tasks]
        out = [f.result() for f in futs]
    mgr.shutdown()
    return out


def pin_self(core=WORKER_CORES[0]):
    import psutil
    psutil.Process().cpu_affinity([core])


def colony_seed(iseed, s):
    """ACO seed convention of 06_benchmark (pl.run(seed=1000 * iseed + s))."""
    return 1000 * iseed + s


def env_info():
    import importlib.metadata as md
    info = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                cpu_count=os.cpu_count())
    for pkg in ("numpy", "scipy", "pandas", "torch", "pyvrp", "joblib"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    try:  # Windows CPU name
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_Processor).NumberOfCores;"
                              "(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors;"
                              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                             capture_output=True, text=True, timeout=60).stdout.split("\n")
        out = [o.strip() for o in out if o.strip()]
        info.update(cpu_name=out[0], cores=int(out[1]), logical=int(out[2]), ram_gb=float(out[3]))
    except Exception as e:  # noqa: BLE001
        info["cpu_query_error"] = repr(e)
    return info
