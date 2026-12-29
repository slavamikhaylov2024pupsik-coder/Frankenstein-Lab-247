import numpy as np
from brian2 import *
from rdkit import Chem

# Constant: Bond dissociation energy for C-F (~485 kJ/mol)
E_BOND = 485.0 

def calculate_degradation(n_spikes, efficiency):
    # E_out = (Spikes * Energy_per_spike) * Efficiency
    # Constraint: E_out <= E_in
    E_in = 520.0 
    E_out = (n_spikes * 0.05) * efficiency
    return min(E_out, E_in)

# Simulation of Spiking Neural Controller for Catalytic Pulse
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.1 * i for i in range(10)]
mon = SpikeMonitor(group)
run(100*ms)

# Numerical Sweep Table using raw Python printing
efficiencies = [0.70, 0.75, 0.80, 0.85, 0.90, 0.94]
header = f"{'Efficiency':<12} {'Spikes':<10} {'E_Out_kJ':<12} {'Deg_Ratio':<12}"
print(header)
print("-" * len(header))

for eff in efficiencies:
    spikes = int(len(mon.t))
    energy_out = calculate_degradation(spikes, eff)
    deg_ratio = energy_out / E_BOND
    print(f"{eff:<12.2f} {spikes:<10d} {energy_out:<12.4f} {deg_ratio:<12.4f}")

# SMILES validation for target molecule (GenX)
# GenX: O=C(O)C(F)(F)OC(F)(F)C(F)(F)F
mol = Chem.MolFromSmiles('OC(=O)C(F)(F)OC(F)(F)C(F)(F)F')
print(f"Molecule atoms: {mol.GetNumAtoms()}")