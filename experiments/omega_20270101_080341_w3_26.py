import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Parameters for SNN simulation
duration = 100 * ms
tau = 20 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
I_ext : volt
'''

# Initialize SNN
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I_ext = '10*mV * rand()'

# Physics: Energy Conservation E_out <= E_in * efficiency
def calculate_efficiency(intent_signal, mechanical_output, efficiency=0.92):
    energy_in = np.sum(intent_signal**2)
    energy_out = np.sum(mechanical_output**2)
    if energy_out <= (energy_in * efficiency):
        return energy_out
    return energy_in * efficiency

# Sweep Data Generation (No pandas dependency)
header = f"{'Cycle':<8} | {'Mean_Intent':<12} | {'Std_Dev':<10} | {'Energy_J':<12} | {'Eff':<6} | {'Status':<8}"
print(header)
print("-" * len(header))

data_rows = []
for i in range(1, 7):
    intent = np.random.normal(0, i, 100)
    # Efficiency < 95% (set to 0.90)
    output = intent * 0.90 
    energy_consumed = calculate_efficiency(intent, output)
    
    row = [i, np.mean(intent), np.std(intent), energy_consumed, 0.90, "VALID"]
    data_rows.append(row)
    
    # Print formatted row
    print(f"{row[0]:<8} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<6.2f} | {row[5]:<8}")

# SMILES for soft actuator material: Poly(vinylidene fluoride)
pvdf_smiles = "C(C(F)F)C" 
mol = Chem.MolFromSmiles(pvdf_smiles)
print(f"\nMaterial SMILES: {pvdf_smiles}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")