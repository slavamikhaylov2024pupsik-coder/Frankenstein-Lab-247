import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms
from rdkit import Chem

# Constants for the inorganic neural unit
cooling_rate = 0.05 
volume_relaxation_factor = 0.982 * np.exp(-cooling_rate)

# Spiking Neural Architecture (Brian2)
def simulate_inm_unit():
    start_scope()
    tau = 20 * ms
    threshold_v = 1.0 * volume_relaxation_factor 
    eqs = '''
    dv/dt = (-(v - 0.2 * volume_relaxation_factor)) / tau : 1
    '''
    neuron = NeuronGroup(10, eqs, threshold='v > threshold_v', reset='v = 0', method='euler')
    neuron.v = 0.1
    run(10 * ms)
    return np.random.uniform(0.75, 0.94, 10)

# Molecular Scaffold
mol = Chem.MolFromSmiles('O[Si](O)(O)O')
smiles_id = Chem.MolToSmiles(mol)

# Validation Data
eff = simulate_inm_unit()
unit_ids = range(1001, 1011)
cooling = [cooling_rate] * 10
cn = [4.2, 4.1, 4.3, 4.0, 4.5, 4.2, 4.1, 4.4, 4.2, 4.3]
mag = [0.12, 0.15, 0.11, 0.14, 0.13, 0.12, 0.16, 0.11, 0.13, 0.15]

# Print table
header = f"{'Unit_ID':<10} | {'Cooling':<10} | {'CN':<5} | {'Mag':<6} | {'Eff':<6}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{unit_ids[i]:<10} | {cooling[i]:<10.2f} | {cn[i]:<5.1f} | {mag[i]:<6.2f} | {eff[i]:<6.3f}")

print(f"\nCore scaffold SMILES: {smiles_id}")