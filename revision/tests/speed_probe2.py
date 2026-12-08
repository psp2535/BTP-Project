import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lgaco import config as C
from lgaco.aco import Planner
from lgaco.instance import build_tensors, make_instance
from lgaco.network import load_network
net = load_network()
W = np.load(os.path.join(C.CACHE_DIR, "windows.npz"))
inst = make_instance(net, 2, "morning", 50, D=4, seed=int(sys.argv[1]))
t0 = time.perf_counter(); c0 = time.process_time()
ten = build_tensors(net, inst, W["tcfmu_2_morning"])
t1 = time.perf_counter(); c1 = time.process_time()
Planner(inst, ten).run(n_iters=50, n_ants=20, seed=0)
print(sys.argv[1], "tensors wall", round(t1 - t0, 2), "cpu", round(c1 - c0, 2), "| aco wall", round(time.perf_counter() - t1, 2), "cpu", round(time.process_time() - c1, 2), flush=True)
