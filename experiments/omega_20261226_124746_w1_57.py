import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run
from rdkit import Chem

# BSPG Spiking Neural Simulation Parameters
brian2.prefs.codegen.target = 'numpy'
N = 100
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v = 'rand()'
group.I = 1.5
run(10*ms)

# Simulation of Polaron Trapping Efficiency
def calculate_trapping_efficiency(temp_k, doping_ratio):
    base_eff = 0.92
    temp_factor = np.exp(-temp_k / 300)
    doping_factor = np.tanh(doping_ratio * 10)
    return base_eff * (1 - 0.05 * temp_factor) * doping_factor

doping_levels = np.linspace(0.01, 0.1, 6)
efficiencies = [calculate_trapping_efficiency(300, d) for d in doping_levels]
trap_rates = [500*d for d in doping_levels]
energy_losses = [0.02 * (1-e) for e in efficiencies]
stability_indices = [e * 0.98 for e in efficiencies]

# Reporting Table
header = f"{'Doping_Ratio':<15} | {'Trap_Rate_Hz':<15} | {'Energy_Loss_J':<15} | {'Stability':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(doping_levels)):
    print(f"{doping_levels[i]:<15.3f} | {trap_rates[i]:<15.1f} | {energy_losses[i]:<15.4f} | {stability_indices[i]:<15.4f} | {efficiencies[i]:<10.4f}")

# Chemical representation
mol = Chem.MolFromSmiles('C(C(=O)NCC(=O)NCC(=O)N)N')
print(f"\nSMILES Interface Code: {Chem.MolToSmiles(mol)}")