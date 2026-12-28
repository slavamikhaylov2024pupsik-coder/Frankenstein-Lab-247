import numpy as np
from brian2 import *
from rdkit import Chem

# SNN Simulation: Intention recognition for prosthetic control
# Using explicit namespace to avoid import conflicts
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = np.array([0.5, 0.8, 1.2, 0.4, 0.9, 0.6, 1.1, 0.7, 0.5, 0.8])

# Physics: Efficiency calculation for GSTC-modulated TRIP/TWIP steel
def calculate_efficiency(emg_noise, coupling_factor):
    base_eff = 0.94
    loss = (emg_noise * 0.15) + (1.0 / coupling_factor)
    return base_eff - (loss * 0.05)

modes = ['EMG', 'FMG', 'SMG', 'OMG', 'TRIP_Hybrid', 'SNN_Control']
noise_levels = [0.12, 0.09, 0.15, 0.08, 0.04, 0.02]
coupling = [1.2, 1.5, 1.1, 1.8, 2.5, 4.0]
efficiencies = [calculate_efficiency(n, c) for n, c in zip(noise_levels, coupling)]

# Print table using native formatting
header = f"{'Mode':<15} | {'Noise':<8} | {'Coupling':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(modes)):
    print(f"{modes[i]:<15} | {noise_levels[i]:<8.2f} | {coupling[i]:<10.1f} | {efficiencies[i]:<10.4f}")

# SMILES representation of the interfacial bonding agent
bonding_smiles = "c1ccccc1-C(=O)O[Si](C)(C)O-c2ccccc2"
mol = Chem.MolFromSmiles(bonding_smiles)
if mol:
    mw = sum(atom.GetMass() for atom in mol.GetAtoms())
    print(f"\nStabilization Molecule SMILES: {bonding_smiles}")
    print(f"Molecular Weight: {mw:.2f} g/mol")