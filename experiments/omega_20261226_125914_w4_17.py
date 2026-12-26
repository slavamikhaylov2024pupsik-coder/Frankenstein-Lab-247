import numpy as np
from brian2 import *

# Simulation of the spiking neural response to mechanical degradation
# Using a simple leaky integrate-and-fire model
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.v = 'rand()'
group.I = 'rand()*5'
run(10*ms)

# Physics model: efficiency of ion transport in self-healing concrete
def calculate_efficiency(degradation_rate, ion_mobility):
    entropy_coeff = 0.08 
    efficiency = 1.0 - (degradation_rate * entropy_coeff / (ion_mobility + 0.1))
    return efficiency

rates = np.linspace(0.1, 0.9, 6)
header = f"{'Degradation_Rate':<20} | {'Ion_Mobility':<15} | {'Efficiency_Pct':<15} | {'Status'}"
print(header)
print("-" * len(header))

for r in rates:
    eff = calculate_efficiency(r, 0.5)
    eff_pct = round(eff * 100, 2)
    status = "Active" if eff_pct > 90 else "Degraded"
    print(f"{r:<20.2f} | {0.5:<15.2f} | {eff_pct:<15.2f} | {status}")

# SMILES representation of the self-healing monomer
smiles_monomer = "CO[Si](OC)(OC)C1=CC=CC=C1C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_monomer}")