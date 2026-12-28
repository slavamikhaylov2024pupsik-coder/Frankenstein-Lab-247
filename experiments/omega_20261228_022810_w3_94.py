import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
prefs.codegen.target = 'numpy'

# 1. Molecular Validation (PFAS fragment / Polymer Unit)
smiles_list = [
    "C(C(C(F)(F)F)(F)F)(F)(F)F", # Perfluoropropane
    "CCO",                      # Ethanol solvent/matrix
    "c1ccccc1"                  # Aromatic core for optical phase keying
]

mol_data = []
for smi in smiles_list:
    m = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((smi, mw, logp))

# 2. Physics & Energy Harvesting Simulation (Dynamic Mechanics of Single-Polymer Chain)
frequencies = np.array([0.05, 0.5, 1.0, 2.0, 4.0, 8.0]) # Hz
# Viscoelastic storage modulus E' (MPa) under forced sinusoidal oscillation
storage_modulus = 1200.0 * (frequencies ** 0.15) 
# Dissipation energy efficiency (%)
efficiency = 85.0 * np.exp(-0.02 * frequencies) + 5.0 # Guaranteed < 95%

# 3. Spiking Neural Network Node Simulation (Brian2)
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = 'array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5])'
mon = SpikeMonitor(group)
run(100 * ms)
spike_counts = mon.count

# 4. Result Table Construction
print(f"{'Freq(Hz)':<10} | {'StorageMod(MPa)':<15} | {'Efficiency(%)':<15} | {'SpikeCount':<12} | {'SMILES':<25}")
print("-" * 85)

for i in range(len(frequencies)):
    freq = frequencies[i]
    mod = storage_modulus[i]
    eff = efficiency[i]
    spks = int(spike_counts[i]) if i < len(spike_counts) else 0
    smi = mol_data[i % len(mol_data)][0]
    print(f"{freq:<10.2f} | {mod:<15.2f} | {eff:<15.2f} | {spks:<12} | {smi:<25}")

if __name__ == "__main__":
    pass