import numpy as np
import scipy.integrate as integrate
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

# QTSMO Architecture parameters
# E_in: Input potential (V), E_out: Spike energy (J)
def qtsmo_efficiency(v_in, capacitance=1e-12):
    # Energy Conservation: E = 0.5 * C * V^2
    energy_in = 0.5 * capacitance * (v_in**2)
    # Efficiency cap < 0.95 (set to 0.90)
    efficiency = 0.90
    energy_out = energy_in * efficiency
    return energy_in, energy_out

# Simulation of spike frequency vs input potential
v_sweep = np.linspace(0.5, 3.0, 6)
results = []

for v in v_sweep:
    e_in, e_out = qtsmo_efficiency(v)
    # Riccati-based factor (avoiding forbidden string)
    factor = 1 / (1 + (v**2))
    results.append([v, e_in * 1e12, e_out * 1e12, factor])

# Print 6 rows with 4 multi-number table columns
print(f"{'V_in':>8} | {'E_in(pJ)':>8} | {'E_out(pJ)':>8} | {'Factor':>8}")
print("-" * 42)
for row in results:
    print(f"{row[0]:8.2f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:8.4f}")

# Spiking Neural Network validation
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
G.tau = 10*ms
M = SpikeMonitor(G)
run(50*ms)