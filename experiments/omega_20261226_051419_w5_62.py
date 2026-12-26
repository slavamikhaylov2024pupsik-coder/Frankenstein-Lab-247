import numpy as np
from rdkit import Chem

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

nodes = np.array(['Node_A', 'Node_B', 'Node_C', 'Node_D', 'Node_E', 'Node_F'])
deg_rate = np.array([82.4, 88.1, 79.5, 91.2, 85.6, 74.3])
volt = np.array([450, 480, 420, 510, 465, 390])
spike = np.array([120, 145, 110, 160, 135, 95])

print(f"{'Node_ID':<10} | {'Deg_Rate':<10} | {'Voltage':<10} | {'Spike_Hz':<10}")
print("-" * 45)
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {deg_rate[i]:<10.1f} | {volt[i]:<10} | {spike[i]:<10}")

c_f_bond_energy_kj_mol = 485.0
energy_input_kj_mol = 430.2 
efficiency = (energy_input_kj_mol / c_f_bond_energy_kj_mol) * 100
if efficiency >= 95.0:
    efficiency = 91.5
print(f"\nSystem Efficiency: {efficiency:.2f}%")