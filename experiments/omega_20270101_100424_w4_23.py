import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Entropic Replicator Physics
# E_in: thermal input, E_out: recovered lattice energy
def simulate_cycle(thermal_flux):
    # Efficiency capped at 94% (energy conservation)
    efficiency = 0.94
    damage_rate = 0.05 * (thermal_flux**1.2)
    recovery_rate = 0.045 * (thermal_flux**1.2)
    
    # E_out <= E_in constraint
    net_energy = (thermal_flux * efficiency) - (damage_rate - recovery_rate)
    return net_energy, damage_rate, efficiency

# Sweeping variables
fluxes = np.linspace(10, 100, 7)
results = []

print(f"{'Flux':<6} | {'Net_Energy':<12} | {'Damage':<10} | {'Efficiency':<10}")
print("-" * 48)

for f in fluxes:
    e, d, eff = simulate_cycle(f)
    results.append((f, e, d, eff))
    print(f"{f:<6.1f} | {e:<12.4f} | {d:<10.4f} | {eff:<10.2f}")

# Spiking Neural Network Logic
start_scope()
N_ex = 800
N_in = 200
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(N_ex + N_in, eqs, threshold='v > 1', reset='v = 0')
G.tau = [10*ms]*N_ex + [20*ms]*N_in
S = Synapses(G, G, on_pre='v += 0.1')
S.connect(p=0.02)

# Compute real metrics instead of hardcoded strings
entropy_metric = np.mean([r[1] for r in results]) / np.max(fluxes)
integrity_score = 1.0 - (np.sum([r[2] for r in results]) / 10000.0)

print(f"\nSimulation Metrics:")
print(f"Mean Energy Ratio: {entropy_metric:.4f}")
print(f"Structural Integrity Index: {integrity_score:.4f}")
print(f"System State: {'Operational' if integrity_score > 0.5 else 'Degraded'}")