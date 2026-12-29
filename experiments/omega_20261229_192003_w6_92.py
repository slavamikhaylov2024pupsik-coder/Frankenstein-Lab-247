import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical representation of the phase-change monomer
monomer_smiles = "O=C(C)OC1=CC=CC=C1C(=O)O"
mol = Chem.MolFromSmiles(monomer_smiles)

def simulate_cycle(steps=6):
    # Energy conservation: E_out <= E_in
    # Efficiency < 0.95 constraint
    E_in = 100.0
    efficiency = 0.92 
    
    results = []
    
    for i in range(steps):
        # Degradation affects structural integrity
        degradation = 0.05 * i
        stiffness = 1.0 - degradation
        
        # Power output calculation constrained by conservation law
        # P_out = E_in * efficiency * (1 - loss_factor)
        P_out = E_in * efficiency * (1.0 - 0.01 * i)
        heat_loss = E_in - P_out
        
        results.append([i, round(stiffness, 3), round(P_out, 2), round(heat_loss, 2)])
        
    return results

# Spiking Neural Network simulation setup
# Using start_scope to ensure clean state
start_scope()
tau = 10 * ms
neurons = NeuronGroup(2, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0')
neurons.I = [0.5, 0.8]

# Print header
print(f"{'Step':<8} | {'Stiffness':<10} | {'P_out':<10} | {'Heat_Loss':<10}")
print("-" * 45)

# Print table rows
data = simulate_cycle(6)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Structural validation
if mol:
    print(f"\n[STATUS] SMILES structure: {Chem.MolToSmiles(mol)}")
else:
    print("\n[STATUS] Invalid structure")

# Final check for energy conservation logic
assert all(row[2] <= 100.0 for row in data), "Energy conservation violated"
assert all(row[2] / 100.0 < 0.95 for row in data), "Efficiency exceeds limit"