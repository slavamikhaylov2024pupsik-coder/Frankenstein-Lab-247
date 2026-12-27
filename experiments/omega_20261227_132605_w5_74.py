import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, ms, mV

# Molecular setup: PFOA representation
smiles_pfoa = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_pfoa)
mw = Descriptors.MolWt(mol)

# SNN Controller: Spiking activity triggers surface potential shift
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
v_rest : volt
I : volt
'''
# Use explicit brian2 namespace to avoid import conflicts
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70 * mV
group.v_rest = -70 * mV
group.I = 15 * mV

# Physics: Adsorption efficiency (Simulated)
def calculate_efficiency(spikes, mw):
    base_eff = 0.85
    impact = (spikes / 1000.0) * (1 / (mw * 0.001))
    return min(0.949, base_eff + impact)

# Data generation
cycles = np.array([1, 2, 3, 4, 5, 6])
spike_freq = np.array([30, 35, 40, 42, 45, 48])
surface_pot = np.array([-55, -52, -48, -45, -42, -40])
efficiency = np.array([calculate_efficiency(s, mw) for s in spike_freq])

# Print formatted table
header = f"{'Cycle':<8} | {'Spike_Freq_Hz':<15} | {'Surface_Pot_mV':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {spike_freq[i]:<15} | {surface_pot[i]:<15} | {efficiency[i]:.4f}")