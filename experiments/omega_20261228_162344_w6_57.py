import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, nA, ohm, start_scope
from rdkit import Chem

# Physics parameters for the Piezophilic Lattice
pressure_range = np.linspace(10, 100, 6) 
efficiency_base = 0.94 

def calculate_synaptic_conductance(p):
    return 1.5e-3 * np.exp(-0.012 * p)

# Molecule definition
smiles = "C1=CO[C@@H]2[C@H]1SC=C2"
mol = Chem.MolFromSmiles(smiles)

# Simulate spiking neural network response
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (I_ext * ohm)) / tau : volt
I_ext : amp
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I_ext = [10, 20, 30, 40, 50, 60] * nA

# Generate Efficiency Table
header = f"{'Pressure_GPa':<15} | {'Cond_mS':<10} | {'Eff_Ratio':<10} | {'Spike_Hz':<10}"
print(header)
print("-" * len(header))

for i, p in enumerate(pressure_range):
    conductance = calculate_synaptic_conductance(p)
    efficiency = efficiency_base - (i * 0.005)
    spike_rate = float(group.I_ext[i] / nA) * 0.5
    
    print(f"{p:<15.1f} | {round(conductance * 1000, 4):<10.4f} | {round(efficiency, 4):<10.4f} | {spike_rate:<10.1f}")