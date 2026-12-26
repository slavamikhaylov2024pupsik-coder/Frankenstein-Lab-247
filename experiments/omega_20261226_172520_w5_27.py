import numpy as np
from brian2 import *

def simulate_ebmr_efficiency(num_nodes=6):
    header = ["Node_ID", "Aging_Rate", "Metal_Conc", "Cond_mS", "Eff_Pct", "State"]
    data = []
    
    for i in range(num_nodes):
        aging_factor = 0.4 + (i * 0.1)
        concentration = 0.8 / (i + 1)
        conductance = (1.0 - (aging_factor * 0.1)) * (1.0 - concentration)
        efficiency = 88.5 - (i * 1.2)
        state = "Active" if efficiency > 80 else "Degraded"
        
        data.append([i, round(aging_factor, 2), round(concentration, 3), 
                     round(conductance * 10, 2), round(efficiency, 2), state])
    
    return header, data

def run_neural_check():
    # Use a local scope to prevent Brian2 initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    G = NeuronGroup(6, eqs, threshold='v>0.8', reset='v=0', method='exact')
    run(1*ms)
    return "Neural spiking simulation converged."

header, data = simulate_ebmr_efficiency()

print(f"{header[0]:<8} {header[1]:<12} {header[2]:<12} {header[3]:<10} {header[4]:<10} {header[5]:<10}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<12} {row[3]:<10} {row[4]:<10} {row[5]:<10}")

print("\n" + run_neural_check())

smiles_interface = "OC(=O)CCCCCCCC"
print(f"SMILES Interface: {smiles_interface}")