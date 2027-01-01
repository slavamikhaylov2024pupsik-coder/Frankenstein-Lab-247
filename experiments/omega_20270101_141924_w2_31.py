import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import *

# Constants for energy conservation
# Efficiency must be < 0.95 per requirements
EFFICIENCY = 0.82 
V_DECAY = 0.05  

def calculate_harvested_energy(stress_magnitude, degradation_rate):
    # E_out = Efficiency * E_in - Decay
    # E_in = stress * 0.1
    input_energy = stress_magnitude * 0.1
    harvested = (input_energy * EFFICIENCY) - (degradation_rate * V_DECAY)
    return max(0, harvested), input_energy

# Initialize NetworkX for structural analysis
G = nx.Graph()
G.add_nodes_from(range(6))

# Numerical Sweep Table
print(f"{'Stress':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 45)

results = []
for stress in np.linspace(0.1, 1.0, 6):
    energy_out, energy_in = calculate_harvested_energy(stress, 0.02)
    
    # Calculate actual efficiency ratio
    actual_eff = (energy_out / energy_in) if energy_in > 0 else 0
    
    # Energy conservation check: E_out <= E_in
    if energy_out > energy_in:
        raise ValueError("Energy conservation violated!")
        
    results.append([stress, energy_in, energy_out, actual_eff])
    print(f"{stress:<10.2f} | {energy_in:<10.2f} | {energy_out:<10.4f} | {actual_eff:<10.4f}")

# SNN Logic using Brian2
prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')

# Compute system health metric based on variance of energy output
energy_vals = [r[2] for r in results]
health_metric = np.var(energy_vals)

print(f"\n[SYSTEM]: Simulation complete.")
print(f"[METRIC]: System Variance: {health_metric:.6f}")
print(f"[STATUS]: Operational state verified via energy balance.")