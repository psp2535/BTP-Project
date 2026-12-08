# Learning-Guided Ant Colony Optimization for Time-Dependent Multi-Depot Green Vehicle Routing With Forecast Urban Traffic

Research code, derived data and results of our B.Tech project at **ABV-IIITM Gwalior**, supervised by **Dr. Bhanu Chander**.

🌐 **Live demo:** [fleetmaster-api.vercel.app](https://fleetmaster-api.vercel.app/) — a simplified interactive illustration (code in [td-dijkstra-aco-router](https://github.com/psp2535/td-dijkstra-aco-router)); its numbers are not results of this study.

The study plans delivery tours for a mixed fleet that leaves from several depots, before the vehicles depart and with a *forecast* of the traffic they will meet. It asks how much a learned guidance signal improves a time-dependent ant colony, and it scores every plan by driving it in the traffic that was actually observed.

> **Where to look.** The current study is in **[`revision/`](revision/)**. An earlier version of the project is **superseded** and its code has been removed from this repository — see [Earlier version](#earlier-version-superseded) before using or citing any of it.

---

## 👥 Team

| | Name | GitHub | LinkedIn |
|:-:|---|---|---|
| <img src="https://github.com/psp2535.png?size=80" width="60" /> | **Pathange Sai Pranav** | [@psp2535](https://github.com/psp2535) | [pathangesaipranav](https://www.linkedin.com/in/pathangesaipranav/) |
| <img src="https://github.com/suri5790.png?size=80" width="60" /> | **Chakali Surendra** | [@suri5790](https://github.com/suri5790) | [surendrachakali](https://www.linkedin.com/in/surendrachakali/) |
| <img src="https://github.com/Satwik2529.png?size=80" width="60" /> | **Duppala Satwik** | [@Satwik2529](https://github.com/Satwik2529) | [satwik2529dsk](https://www.linkedin.com/in/satwik2529dsk/) |

**Supervisor:** Dr. Bhanu Chander, ABV-IIITM Gwalior

---

## The study in brief

| | |
|---|---|
| **Problem** | Multi-depot, time-dependent, heterogeneous-fleet green vehicle routing. One objective: fixed vehicle cost + driver cost + fuel cost. |
| **Data** | Microsoft T-Drive taxi trajectories, Beijing, 2–8 February 2008 (10,357 taxis, 17.66 million GPS fixes). |
| **Road network** | Grid network of 212 nodes and 1,286 directed edges with time-dependent speeds. |
| **Fuel model** | Comprehensive modal emission model (CMEM) with published vehicle parameters. Fuel and CO₂ are model estimates, not measurements. |
| **Forecaster (TCFMu)** | XGBoost classifier of the congestion state of each cell and hour, using only information available at dispatch. |
| **Planner** | Exact time-dependent shortest paths, then a fleet-level ant colony (20 ants × 100 iterations) that chooses depots, vehicle classes, customer allocation and visiting order together. |
| **LG-ACO** | The same colony with its visibility multiplied by a learned correction (a small network trained with REINFORCE on development days). |
| **Protocol** | Development days 2–4 February; test days 5–8 February, each forecast with models fitted only on earlier days. 90 test instances (20, 50 and 100 customers). Paired differences with 95 % bootstrap intervals and Wilcoxon signed-rank tests. |

## Main results

Realised cost on the 90 test instances, as paired difference in per cent (negative = first method cheaper), with the 95 % bootstrap interval. Source: [`revision/results/tables.txt`](revision/results/tables.txt).

| Comparison | 20 customers | 50 customers | 100 customers |
|---|---|---|---|
| LG-ACO vs TD-ACO | +0.9 [−0.3, +2.1] | −10.1 [−10.8, −9.3] | −15.7 [−16.3, −15.1] |
| LG-ACO vs class-aware TD-ACO | +1.7 [+0.8, +2.7] | −3.6 [−4.1, −3.2] | −7.5 [−8.1, −7.0] |
| TD-ACO vs classical ACO (no traffic forecast) | −0.3 [−1.0, +0.4] | −0.2 [−0.8, +0.4] | −0.6 [−1.2, −0.0] |
| TD-ACO with perfect traffic information vs with the forecast | −0.1 [−0.7, +0.5] | −0.2 [−0.8, +0.3] | +0.1 [−0.5, +0.7] |

What the numbers say, including where the method does not help:

- The learned guidance lowers the cost clearly on medium and large instances. On small instances (20 customers) it gives no gain, and it is slightly worse than the class-aware baseline.
- A large part of the gain comes from choosing the vehicle class better: the hand-written class-aware baseline recovers more than half of it.
- Planning with time-dependent forecasts instead of average speeds changes the cost by well under 1 % on this network, and perfect traffic information would not have helped either.
- TCFMu predicts the congestion state correctly in 65.4 % of the held-out cell-hours.

## Repository layout

| Path | Content |
|---|---|
| [`revision/`](revision/) | **Current study**: package `lgaco/`, numbered experiment scripts, tests, results, figures. Start with [`revision/README.md`](revision/README.md). |
| `release/` | Raw T-Drive taxi files (`taxi_log_2008_by_id/`), read by `revision/scripts/01_build_data.py`, and the user guide of the data set. |
| `interactive_simulation.py`, `outputs/`, `requirements.txt` | Streamlit dashboard of the earlier version (superseded, see below). |

## Reproducing

```bash
cd revision
pip install -r requirements.txt
python scripts/01_build_data.py     # raw taxi files -> cache/aggregate.npz
python tests/smoke_core.py          # travel-time model, exact search, fuel model
```

The full sequence of experiment scripts, with what each one writes, is in [`revision/README.md`](revision/README.md). Every table of the paper is generated from `revision/results/` by a script; no number is typed by hand.

---

## Earlier version (superseded)

The first version of the project was called *GNN-Enhanced ACO for Dynamic and Green Multi-Depot Vehicle Routing in Smart Cities* (also IM-VRM / DeepACO). Its code, documents and diagrams have been removed from this repository; they can still be inspected in the git history at commit `3ec40f5`. The only files of that version left here are a small Streamlit dashboard (`interactive_simulation.py` with `outputs/deep_aco_comparison.csv` and the root `requirements.txt`), which displays numbers of the earlier version.

**Do not use or cite the results and claims of the earlier version.** When we checked it against its own code we found that:

- the learned method was evaluated on the same instances it was trained on;
- each vehicle was routed on its own with a random depot, so the problem solved was not a multi-depot problem;
- the methods that were compared minimised different objectives;
- the congestion forecaster used information from the hour it was predicting, and the accuracy stated in the earlier documents (91.4 %) is not produced by the code — its own output gives about 60 %;
- the results table of the earlier README and paper (including "23 % less CO₂", "75 % fewer iterations" and the significance statement) could not be reproduced from the code and is withdrawn;
- the scalability and sensitivity figures of the earlier version were computed from formulas and not from solver runs;
- the fuel model was an uncalibrated step function of speed.

The current study was written from scratch for these reasons: it re-runs every experiment from the raw data and reports the results as they came out, including the less favourable ones.

## Data

The taxi trajectories are the T-Drive sample released by Microsoft Research. If you use them, please cite:

- J. Yuan, Y. Zheng, X. Xie, and G. Sun, "Driving with knowledge from the physical world," in *Proc. ACM SIGKDD*, 2011.
- J. Yuan, Y. Zheng, C. Zhang, W. Xie, X. Xie, G. Sun, and Y. Huang, "T-Drive: Driving directions based on taxi trajectories," in *Proc. ACM SIGSPATIAL GIS*, 2010.
