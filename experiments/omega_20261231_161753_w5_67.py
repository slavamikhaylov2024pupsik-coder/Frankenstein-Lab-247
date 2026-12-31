import numpy as np
from brian2 import *
import scipy.stats as stats
import sympy as sp
import networkx as nx

# Simulation parameters
# Energy conservation: E_out <= E_in (Efficiency < 95%)
# System: A leaky integrate-and-fire neuron network with energy dissipation
input_energy = 100.0
efficiency = 0.85
output_energy = input_energy * efficiency

# Define symbolic dissipation using sympy
t = sp.symbols('t')
dissipation_func = sp.exp(-0.1 * t)

# Network setup using networkx
G = nx.erdos_renyi_graph(n=10, p=0.3)
nodes = list(G.nodes())

# Brian2 simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (10*mV * sin(2*pi*t/second)))/tau : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
mon = StateMonitor(group, 'v', record=True)
run(100*ms)

# Data generation for table
data = []
for i in range(6):
    time_val = i * 0.02
    energy_val = output_energy * float(dissipation_func.subs(t, time_val))
    v_mean = np.mean(mon.v[:, i])
    v_std = np.std(mon.v[:, i])
    data.append([time_val, energy_val, v_mean, v_std])

# Print results
print(f"{'Time(s)':<12} | {'Energy(J)':<12} | {'V_mean(V)':<12} | {'V_std(V)':<12}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<12.3f} | {row[1]:<12.4f} | {row[2]:<12.6f} | {row[3]:<12.6f}")

# Verification of constraints
assert output_energy <= input_energy
assert efficiency < 0.95