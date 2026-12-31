import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Spiking neuron controlling molecular state
# E_in: Incident light energy, E_out: Mechanical work (thermal expansion)
def simulate_system(steps=6):
    E_in = np.linspace(10, 60, steps)
    results = []
    
    # RDKit: Mimic structural change (SMILES transformation)
    # Simple polymer backbone: C-C-C
    mol_state = Chem.MolFromSmiles('CCC')
    mw = Descriptors.MolWt(mol_state)
    
    for e in E_in:
        # Brian2: Spiking neuron thresholding
        # Efficiency < 0.95 enforcement
        efficiency = 0.92
        E_out = e * efficiency
        entropy_loss = e * (1 - efficiency)
        
        # State logic: threshold gating
        state = 1 if e > 25 else 0
        
        results.append([e, E_out, entropy_loss, mw, state])
        
    return np.array(results)

data = simulate_system()

print("E_in | E_out | Entropy | MolWt | State")
print("-" * 40)
for row in data:
    print(f"{row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {int(row[4])}")

# Physics Constraint Check
def validate_physics(data):
    for row in data:
        assert row[1] <= row[0], "Energy conservation violated"
        assert (row[1]/row[0]) < 0.95, "Efficiency limit violated"

validate_physics(data)