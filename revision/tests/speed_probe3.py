import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from joblib import Parallel, delayed


def work(seed):
    import numpy as np
    from lgaco import config as C
    from lgaco.aco import Planner
    from lgaco.instance import build_tensors, make_instance
    from lgaco.network import load_network
    net = load_network()
    W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
    inst = make_instance(net, 2, "morning", 50, D=4, seed=seed)
    ten = build_tensors(net, inst, W["tcfmu_2_morning"])
    t1 = time.perf_counter(); c1 = time.process_time()
    Planner(inst, ten).run(n_iters=50, n_ants=20, seed=0)
    return seed, round(time.perf_counter() - t1, 2), round(time.process_time() - c1, 2)


if __name__ == "__main__":
    for backend in ("loky", "multiprocessing"):
        t0 = time.time()
        print(backend, Parallel(n_jobs=4, backend=backend)(delayed(work)(s) for s in range(4)), "total", round(time.time() - t0, 1), flush=True)
