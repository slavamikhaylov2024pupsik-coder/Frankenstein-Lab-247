import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# Molecule processing
mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')
print(f"Molecule SMILES: {Chem.MolToSmiles(mol)}")

def simulate_energy_flow(input_energy, efficiency=0.92):
    # Enforce efficiency < 0.95 and energy conservation
    eff = min(efficiency, 0.949)
    output = input_energy * eff
    heat_loss = input_energy - output
    return output, heat_loss, eff

# Table header
print(f"\n{'Cycle':<8} | {'E_In_J':<10} | {'E_Out_J':<10} | {'E_Loss_J':<10} | {'Efficiency':<10}")
print("-" * 60)

# Generate 6 rows of simulation data
for i in range(1, 7):
    e_in = i * 150.5
    e_out, heat, eff = simulate_energy_flow(e_in)
    print(f"{i:<8} | {e_in:<10.1f} | {e_out:<10.1f} | {heat:<10.1f} | {eff:<10.3f}")

# Metabolic controller using Brian2 spiking neurons
start_scope()
tau = 10*ms
# Define membrane potential dynamics
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Initialize neurons representing metabolic channels
group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9]
M = SpikeMonitor(group)

# Run simulation
run(50*ms)

# Output results
print(f"\nSpike count per metabolic channel: {list(M.count)}")
print(f"Boltzmann constant reference: {const.k:.2e}")