import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lgaco.aco import Planner
pool = pickle.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "dev_pool.pkl"), "rb"))
inst, ten = [p for p in pool["val"] if p[0].n == 100][0]
pl = Planner(inst, ten)
t0 = time.perf_counter(); c0 = time.process_time(); pl.run(n_iters=30, n_ants=20, seed=0)
print(sys.argv[1], "wall", round(time.perf_counter() - t0, 2), "cpu", round(time.process_time() - c0, 2), flush=True)
