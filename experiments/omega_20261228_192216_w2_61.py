import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Physics Model: Electron Trapping Efficiency in TiO2-Protein Hybrid
def simulate_trapping_efficiency(temp_k, barrier_ev):
    kb = 8.617e-5
    thermal_prob = np.exp(-barrier_ev / (kb * temp_k))
    # Efficiency capped at 94.9% as requested
    efficiency = (1 - (0.05 + 0.1 * np.random.rand())) * (1 - thermal_prob)
    return min(efficiency * 100, 94.9)

# 2. Molecular Representation
linker_smiles = "O=C(O)c1ccc(N)cc1"
mol = Chem.MolFromSmiles(linker_smiles)
mw = Descriptors.MolWt(mol)

# 3. Spiking Neuron Simulation
# Use a clean scope to avoid initialization conflicts
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3]
run(10*ms)

# 4. Data Generation
header = f"{'Iter':<6} | {'V_In':<8} | {'Temp_K':<8} | {'Eff_%':<8} | {'Stability'}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = simulate_trapping_efficiency(300 + i*50, 0.2)
    stability = "Stable" if eff > 80 else "Metastable"
    print(f"{i+1:<6} | {0.1*(i+1):<8.1f} | {300+i*50:<8} | {eff:<8.2f} | {stability}")

# Validation of Linker
print(f"\nLinker Molecular Weight: {mw:.2f} g/mol")