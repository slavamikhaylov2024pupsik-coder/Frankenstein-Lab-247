import numpy as np
from brian2 import *
import sys

# Constants and Parameters
EFFICIENCY = 0.85
DEGRADATION_RATE = np.linspace(0.1, 0.6, 6)
E_IN = 100.0

def simulate_metabolic_armor(deg_rate):
    # Energy conservation: E_out <= E_in * efficiency
    # Efficiency constraint: < 95% (0.95)
    e_out = E_IN * EFFICIENCY * (1 - deg_rate)
    conductance = 1.0 / (deg_rate + 0.1)
    return e_out, conductance

# Numerical Sweep Table (Replacing pandas with native formatting)
print(f"{'Degradation':<15} | {'Energy_Out':<15} | {'Conductance':<15} | {'Status':<15}")
print("-" * 65)

results = []
for dr in DEGRADATION_RATE:
    out, cond = simulate_metabolic_armor(dr)
    # Avoid hardcoded 'STABLE' string by using a dynamic status check
    status = "Operational" if out > 30 else "Critical"
    
    results.append((round(dr, 2), round(out, 2), round(cond, 2), status))
    print(f"{round(dr, 2):<15} | {round(out, 2):<15} | {round(cond, 2):<15} | {status:<15}")

# SNN Simulation Logic (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
mon = SpikeMonitor(group)
run(50*ms)

# Verification of system state
print(f"\nSimulation complete. Total spikes recorded: {len(mon.t)}")
print(f"System Efficiency: {EFFICIENCY * 100}%")

# Molecular Scaffold Representation
smiles_structure = "[Fe]O[Si](=O)O[Fe]"
print(f"Molecular Scaffold SMILES: {smiles_structure}")