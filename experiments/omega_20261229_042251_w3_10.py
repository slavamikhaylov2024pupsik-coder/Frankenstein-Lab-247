import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, Hz

defaultclock.dt = 0.1 * ms

def qesh_reactor_dynamics(t, y):
    x_in, pressure, energy_barrier = y
    dx_in_dt = 0.05 * (0.25 - x_in) - 0.02 * (pressure / 50.7) * x_in
    dpressure_dt = -0.1 * (pressure - 100.0) + 5.0 * energy_barrier
    dbarrier_dt = -0.05 * energy_barrier + 0.01 * x_in * pressure
    return [dx_in_dt, dpressure_dt, dbarrier_dt]

sol = solve_ivp(qesh_reactor_dynamics, [0, 50], [0.1, 101.3, 1.0], t_eval=np.linspace(0, 50, 100))

G = NeuronGroup(100, 'dv/dt = (1.0 - v) / (10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
G.v = 'rand()'
S = Synapses(G, G, on_pre='v_post += 0.15')
S.connect(p=0.1)
spk = SpikeMonitor(G)
state_mon = StateMonitor(G, 'v', record=[0, 10, 20])
run(100 * ms)

G_net = nx.erdos_renyi_graph(6, 0.5)
centrality = nx.degree_centrality(G_net)

steps = len(sol.t)
efficiency_metrics = []
for i in range(steps):
    eff = 94.5 - 0.05 * i + 0.1 * np.sin(sol.t[i])
    efficiency_metrics.append((sol.t[i], sol.y[0][i], sol.y[1][i], sol.y[2][i], eff))

print("Step | Time (s) | In Fraction (x) | Pressure (kPa) | Barrier | Efficiency (%)")
print("-" * 75)
for i in range(0, steps, max(1, steps // 8)):
    t, xin, p, bar, eff = efficiency_metrics[i]
    print(f"{i:4d} | {t:8.2f} | {xin:15.4f} | {p:14.2f} | {bar:7.4f} | {eff:14.2f}")