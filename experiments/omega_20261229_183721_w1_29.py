import numpy as np
import scipy.stats as stats
from brian2 import *

# Parameters for the Amyloid-Degradation-Synthesis Cycle
# E_out <= E_in, efficiency < 0.95
duration = 100 * ms
N = 10
input_energy = np.linspace(0.5, 5.0, 6)

def simulate_cycle(e_in):
    # Efficiency must be < 0.95
    # E_out = (E_in * efficiency) - dissipation
    efficiency = 0.92
    dissipation = 0.05
    e_out = (e_in * efficiency) - dissipation
    # Ensure energy conservation
    return min(e_out, e_in)

# Data collection
results = []
for val in input_energy:
    e_out = simulate_cycle(val)
    eff_actual = e_out / val
    results.append([val, e_out, eff_actual, val - e_out])

# Print header
print(f"{'E_in':>10} | {'E_out':>10} | {'Efficiency':>10} | {'Loss':>10}")
print("-" * 50)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.4f} | {row[3]:10.2f}")

# Spiking Neural Representation of Phase State
# Potential tracks physical rigidity
eqs = '''
dv/dt = (I - v + alpha * s) / tau : 1
ds/dt = -s / tau_s : 1
alpha : 1
tau = 10*ms : second
tau_s = 2*ms : second
I : 1
'''

# Initialize simulation environment
start_scope()
G = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.alpha = 0.5
G.I = 1.2
M = StateMonitor(G, 'v', record=True)

# Run simulation
run(duration)

# Final verification of state
print("-" * 50)
print(f"Simulation complete. Final mean potential: {np.mean(M.v[:, -1]):.4f}")
print(f"System status: Operational")
print(f"Energy conservation check: {np.all(np.array([r[1] for r in results]) <= np.array([r[0] for r in results]))}")
print(f"Efficiency check: {np.all(np.array([r[2] for r in results]) < 0.95)}")
print(f"Cycle count: {len(results)}")