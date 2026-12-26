import numpy as np
from brian2 import *
from rdkit import Chem

def calculate_system_metrics():
    # Simulation of NV-center density vs Power Harvesting Efficiency
    # Fluence range: 1e9 to 1e17 n/cm2
    fluence = np.linspace(1e9, 1e17, 6)
    n_nv = 10**(-9) * fluence**0.75
    a_eff = 0.5 * (1 - np.exp(-n_nv / 1e5))
    efficiency = 0.94 * a_eff
    
    print(f"{'Fluence (n/cm2)':<20} | {'NV_Density':<15} | {'Aperture':<12} | {'Efficiency':<10}")
    print("-" * 65)
    for i in range(len(fluence)):
        print(f"{fluence[i]:<20.2e} | {n_nv[i]:<15.2f} | {a_eff[i]:<12.4f} | {efficiency[i]:<10.4f}")

calculate_system_metrics()

# Spiking Neuron Architecture
start_scope()
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.I = 2.0
neuron.tau = tau_val

# Molecular representation
mol = Chem.MolFromSmiles('C1[N]2[C@H]3[C@H]1[C@H]4[C@H]2[C@H]34')
if mol:
    print(f"\nMolecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("\nMolecular Scaffold: Invalid SMILES")