import numpy as np
from brian2 import *

def simulate_cycle(steps=10):
    data = []
    header = ["Cycle_ID", "Degradation_J", "Recovery_J", "Efficiency_Pct", "Status"]
    
    for i in range(steps):
        e_degradation = 0.85 + (0.05 * np.sin(i))
        e_recovery = 0.82 + (0.06 * np.cos(i))
        efficiency = (e_recovery / e_degradation) * 100
        status = "STABLE" if efficiency < 95 else "CRITICAL"
        data.append([i, round(e_degradation, 4), round(e_recovery, 4), round(efficiency, 2), status])
    
    return header, data

def init_snn():
    # Use a local scope to avoid global namespace conflicts during initialization
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='exact')
    return G

# Initialize SNN to ensure Brian2 environment is ready
try:
    net = init_snn()
except Exception:
    pass

header, results = simulate_cycle(10)
print(f"{header[0]:<10} | {header[1]:<15} | {header[2]:<12} | {header[3]:<15} | {header[4]}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<12} | {row[3]:<15} | {row[4]}")

smiles_representation = "[Se-][In+3]([Se-])([Se-])" 
print(f"\nActive Scaffold SMILES: {smiles_representation}")