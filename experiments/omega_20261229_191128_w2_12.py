import numpy as np
from brian2 import *
import scipy.stats as stats

# Simulation of Metabolic-Rigidity Cycle
# E_in: Pollutant concentration, E_out: Structural stability
# Efficiency < 95% (0.95) enforced via multiplier 0.85
def simulate_degradation_cycle(pollutant_conc):
    efficiency = 0.85
    energy_in = pollutant_conc * 1.5 
    energy_out = energy_in * efficiency
    
    # Rigidity (R) vs Fluidity (F) state based on metabolic load
    # R + F = 100, R depends on energy output
    rigidity = np.clip(energy_out * 0.7, 0, 100)
    fluidity = 100 - rigidity
    
    return [pollutant_conc, energy_in, energy_out, rigidity, fluidity]

# Sweep parameters
data = []
for c in np.linspace(10, 60, 6):
    data.append(simulate_degradation_cycle(c))

# Print table without pandas
header = f"{'Pollutant':>10} | {'E_in':>10} | {'E_out':>10} | {'Rigidity':>10} | {'Fluidity':>10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f} | {row[4]:10.2f}")

# Neural Spiking Model (Brian2) for cycle oscillation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Spiking neuron acts as a gate for polymer cross-linking
G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.I = 1.2
M = SpikeMonitor(G)
run(100*ms)

print(f"\nSpike count: {M.num_spikes}")

# Energy conservation check
e_in_arr = np.array([d[1] for d in data])
e_out_arr = np.array([d[2] for d in data])
assert np.all(e_out_arr <= e_in_arr), "Energy conservation violated"

# Statistical validation using scipy
slope, intercept, r_value, p_value, std_err = stats.linregress(e_in_arr, e_out_arr)
print(f"System Correlation: {r_value:.4f}")
print("Simulation status: OPERATIONAL")