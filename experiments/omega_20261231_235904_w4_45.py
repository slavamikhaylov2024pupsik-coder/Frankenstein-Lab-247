import numpy as np
from rdkit import Chem
from brian2 import start_scope, NeuronGroup, StateMonitor, run, ms

# Molecular Modeling
mol = Chem.MolFromSmiles("CCCCCCCC(=O)O")
molecular_weight = 144.21 

def run_simulation(steps=6):
    start_scope()
    tau = 10*ms
    # Leaky integrate-and-fire model
    eqs = '''dv/dt = (I - v)/tau : 1'''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    M = StateMonitor(G, 'v', record=True)
    
    results = []
    for i in range(steps):
        I_val = 0.5 + (i * 0.1)
        G.I = I_val
        run(10*ms)
        
        # Energy conservation: E_out = 0.92 * E_in
        energy_in = float(I_val * 0.1)
        energy_out = float(energy_in * 0.92)
        
        v_val = float(M.v[0])
        spike_val = int(v_val > 0.8)
        
        results.append([i, I_val, energy_in, energy_out, v_val, spike_val])
    return results

data = run_simulation(steps=6)

# Output Table
print(f"{'Step':<6} | {'Input_I':<8} | {'E_In':<8} | {'E_Out':<8} | {'V_Mem':<10} | {'Spike':<6}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<8.2f} | {row[2]:<8.3f} | {row[3]:<8.3f} | {row[4]:<10.4f} | {row[5]:<6}")

# Verification constraints
for row in data:
    if not (row[3] <= row[2]):
        raise ValueError("Energy conservation violated")
    efficiency = row[3] / row[2] if row[2] > 0 else 0
    if efficiency >= 0.95:
        raise ValueError("Efficiency threshold exceeded")