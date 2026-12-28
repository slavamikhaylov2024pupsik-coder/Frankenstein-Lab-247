import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_system(n_steps=100):
    k = 0.85 
    deg_rate = np.random.uniform(0.1, 0.9, n_steps)
    v_deg = k * deg_rate
    
    v_th = 0.5
    spikes = [1 if v > v_th else 0 for v in v_deg]
    
    time_steps = list(range(n_steps))
    efficiency = [0.85 * (1 - dr * 0.1) for dr in deg_rate]
    
    return time_steps, deg_rate, v_deg, spikes, efficiency

steps, deg, v_gen, spike, eff = simulate_system(10)

print(f"{'Time_Step':<12} {'Degradation_Rate':<18} {'Voltage_Gen':<14} {'Spike_Event':<13} {'System_Efficiency':<18}")
for i in range(10):
    print(f"{steps[i]:<12} {deg[i]:<18.4f} {v_gen[i]:<14.4f} {spike[i]:<13} {eff[i]:<18.4f}")

smiles = "C[C@H](F)C[C@H](F)C[C@H](F)"
mol = Chem.MolFromSmiles(smiles)
print(f"\nActive Polymer Backbone SMILES: {smiles} (MolWt: {Chem.MolWt(mol):.2f})")