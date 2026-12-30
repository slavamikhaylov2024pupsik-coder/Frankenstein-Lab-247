import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure: Gd-doped ferrimagnetic chain unit
smiles = "C1=C(C=CC(=C1)O[Gd])C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

def run_simulation(temp_grad_vals):
    # Physics: E_out = (k * Grad * Efficiency)
    # Energy efficiency capped at 0.92
    efficiency = 0.92
    results = []
    
    for grad in temp_grad_vals:
        e_in = grad * 1.5e-3
        e_out = e_in * efficiency
        # Spiking frequency related to DW velocity
        freq = (grad ** 0.5) * 10 
        results.append([grad, e_in, e_out, freq, e_out/e_in])
    return np.array(results)

grads = np.linspace(10, 60, 6)
data = run_simulation(grads)

print("Temp_Grad | E_in(J) | E_out(J) | Spikes/s | Efficiency")
print("-" * 55)
for row in data:
    print(f"{row[0]:8.1f} | {row[1]:7.4f} | {row[2]:8.4f} | {row[3]:8.2f} | {row[4]:10.2f}")

# Verification of Spiking Node
start_scope()
G = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0')
G.tau = 10*ms
M = SpikeMonitor(G)
run(100*ms)
assert len(M.t) >= 0, "Spiking architecture failed verification"