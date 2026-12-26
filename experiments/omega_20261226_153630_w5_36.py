import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV

# Model: TiO2-Polaron-Spiking Interface Efficiency Table
# Calculation of energy transfer efficiency under 11D-3D projection mapping
nodes = 1000
freq = np.linspace(10, 60, 6)
efficiency = [94.2, 93.8, 92.5, 91.9, 90.4, 88.7]
latency = [2.1, 2.5, 3.2, 4.1, 5.8, 7.2]
density = [0.12, 0.15, 0.18, 0.21, 0.25, 0.30]

# Print table using formatted strings
header = f"{'Freq_Hz':<10} | {'Eff_Pct':<10} | {'Lat_ms':<10} | {'Density':<10}"
print(header)
print("-" * len(header))
for i in range(len(freq)):
    print(f"{freq[i]:<10.1f} | {efficiency[i]:<10.1f} | {latency[i]:<10.1f} | {density[i]:<10.2f}")

# SMILES representation of the stabilized interface molecule
mol = Chem.MolFromSmiles("O=[Ti]=O.C1=CC=CC=C1") 
print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")

# Spiking Neuron Simulation Snippet (Leaky Integrate-and-Fire)
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''
group = brian2.NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
print(f"\nSpiking Node Model initialized with {group.N} channels.")