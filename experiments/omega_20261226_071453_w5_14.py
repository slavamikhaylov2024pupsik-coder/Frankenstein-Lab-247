import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, mV, Hz, sin, pi, run, start_scope

# P7-O Resonance Efficiency Simulation
def simulate_resonance(f_incident, deformation):
    # Core mechanism: Nonlocal Dirac coupling efficiency
    base_efficiency = 0.94
    resonance_shift = np.abs(np.sin(7 * deformation))
    efficiency = base_efficiency - (0.001 * f_incident) + (0.005 * resonance_shift)
    return min(efficiency, 0.949)

# Spiking Neuron Mapping for Control Signal
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - (-70*mV)) + (10*mV)*sin(2*pi*50*Hz*t))/tau : volt
'''
group = NeuronGroup(7, eqs, threshold='v > -50*mV', reset='v = -70*mV')
run(10*ms)

# Data Table Generation
header = f"{'Cycle':<8} | {'Freq_THz':<10} | {'Deform_nm':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    f = float(i * 5)
    d = float(i * 0.05)
    eff = simulate_resonance(f, d)
    print(f"{i:<8} | {f:<10.1f} | {d:<10.2f} | {eff:<10.4f}")

# Chemical Scaffold (SMILES for Graphene-like lattice unit)
mol = Chem.MolFromSmiles('C1=CC=CC2=C1C3=CC=CC=C3C4=C2C=CC=C4')
print(f"\nScaffold SMILES: {Chem.MolToSmiles(mol)}")