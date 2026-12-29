import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation of Atropine
mol = Chem.MolFromSmiles('CN1C2CC(CC1C3C2C(C3)OC(=O)C(CO)C4=CC=CC=C4)OC(=O)C(CO)C5=CC=CC=C5') 
mw = Descriptors.MolWt(mol)

def simulate_system(input_potential):
    # Physics: E_out = efficiency * E_in (Energy conservation: E_out <= E_in)
    # Efficiency is 0.82 (< 0.95)
    efficiency = 0.82
    energy_in = input_potential * 1.5
    energy_out = energy_in * efficiency
    return energy_out

# Spiking Neuron simulation parameters
prefs.codegen.target = 'numpy'
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0')

results = []
print(f"{'Input_V':<10} | {'Mol_Scale':<10} | {'E_Out':<10} | {'Spikes':<10}")
print("-" * 45)

for p in np.linspace(1.0, 6.0, 6):
    e_out = simulate_system(p)
    group.I = p
    # Monitor spikes
    M = SpikeMonitor(group)
    run(10*ms)
    
    row = {
        'Input_Potential_V': round(p, 2),
        'Molecular_Weight_Scale': round(mw/100, 2),
        'Energy_Out_Joules': round(e_out, 2),
        'Spike_Count': M.num_spikes
    }
    results.append(row)
    print(f"{row['Input_Potential_V']:<10} | {row['Molecular_Weight_Scale']:<10} | "
          f"{row['Energy_Out_Joules']:<10} | {row['Spike_Count']:<10}")