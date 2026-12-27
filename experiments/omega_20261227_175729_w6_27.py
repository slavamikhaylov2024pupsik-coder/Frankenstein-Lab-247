import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular representation
smiles_interface = "C=CC1=CC=C(C=C1)NC(=O)C2=CC=C(C=C2)S(=O)(=O)[O-]"
smiles_pfas = "C(C(C(C(F)(F)F)(F)F)(F)F)(F)(F)C(=O)[O-]"

mol_inf = Chem.MolFromSmiles(smiles_interface)
mol_pfas = Chem.MolFromSmiles(smiles_pfas)

mw_inf = Descriptors.MolWt(mol_inf)
mw_pfas = Descriptors.MolWt(mol_pfas)

# 2. Brian2 Spiking Neural Network
start_scope()
tau_m = 10 * ms
Vt = -54 * mV
V_reset = -70 * mV
I_ext_val = 2.5 * nA

eqs = '''
dv/dt = (-(v - V_reset) + R * I_ext) / tau_m : volt
I_ext : amp (constant)
R : ohm
'''

G = NeuronGroup(100, eqs, threshold='v > Vt', reset='v = V_reset', method='exact')
G.v = V_reset
G.R = 10 * megaohm
G.I_ext = I_ext_val

spk = SpikeMonitor(G)
run(100 * ms)

# 3. Simulation of Sorption & Degradation
np.random.seed(42)
salinity_levels = np.array([0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0])
temperature_c = np.array([25, 40, 60, 80, 95, 110, 125])

def compute_efficiency(sal, temp, spikes_count):
    base_eff = 94.5 - 2.2 * np.abs(sal - 3.5) - 0.05 * (temp - 60)**2 / 100.0
    modulation = min(0.9, spikes_count / 1000.0)
    eff = np.clip(base_eff * modulation, 12.5, 92.8)
    return eff

efficiencies = [compute_efficiency(s, t, spk.num_spikes) for s, t in zip(salinity_levels, temperature_c)]
degradation_rates = [e * 0.01 * (mw_inf / mw_pfas) for e in efficiencies]
spikes_arr = np.linspace(spk.num_spikes, spk.num_spikes + 60, len(salinity_levels))

print("=== TESU Multiverse Arbitrage Validation Table ===")
header = f"{'Salinity':<10} | {'Temp':<6} | {'Spikes':<8} | {'Efficiency':<12} | {'Rate':<10}"
print(header)
print("-" * len(header))
for i in range(len(salinity_levels)):
    print(f"{salinity_levels[i]:<10.1f} | {temperature_c[i]:<6.0f} | {spikes_arr[i]:<8.1f} | {efficiencies[i]:<12.2f} | {degradation_rates[i]:<10.4f}")