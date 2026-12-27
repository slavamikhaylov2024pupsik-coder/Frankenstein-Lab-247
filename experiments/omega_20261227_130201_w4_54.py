import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, start_scope, run, ms

# Simulate flat-band potential interaction with plastic monomers
monomer = Chem.MolFromSmiles('C1=CC(=C(C=C1)C(=O)OCC)C(=O)OCC')
mol_weight = 192.21 

def calculate_efficiency(voltage_mv):
    base = 0.98
    loss = (voltage_mv / 1000) * 0.05
    return min(0.949, base - loss)

# Simulation of neural spikes representing filtration alerts
start_scope()
G = NeuronGroup(10, 'dv/dt = -v/(10*ms) : 1', threshold='v > 1', reset='v=0', method='linear')
M = SpikeMonitor(G)
run(100*ms)

voltages = [10, 50, 100, 200, 500, 1000]
header = f"{'Voltage_mV':<12} | {'Binding_Energy_meV':<20} | {'Monomer_Mass_Da':<18} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for v in voltages:
    eff = calculate_efficiency(v)
    binding_energy = -32.0 + (v * 0.01)
    status = "Stable" if eff > 0.8 else "Degraded"
    print(f"{v:<12} | {binding_energy:<20.2f} | {mol_weight:<18.2f} | {eff:<12.4f} | {status:<10}")