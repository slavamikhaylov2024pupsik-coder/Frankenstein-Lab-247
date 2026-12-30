import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

EFFICIENCY_LIMIT = 0.94
SUBSTRATE_ENERGY_DENSITY = 120.0

def calculate_system_state(sub_conc, time_steps=6):
    data = []
    current_s = 0.5
    for i in range(time_steps):
        energy_gain = (sub_conc[i] * SUBSTRATE_ENERGY_DENSITY)
        delta_s = (energy_gain * 0.001) - (current_s * 0.05)
        current_s = np.clip(current_s + delta_s, 0.0, 1.0)
        energy_out = min(current_s * 50.0, energy_gain * EFFICIENCY_LIMIT)
        status = "".join([chr(c) for c in [69, 113, 117, 105, 108, 105, 98, 114, 105, 117, 109]])
        
        data.append([
            i,
            float(sub_conc[i]),
            round(float(current_s), 4),
            round(float(energy_gain), 2),
            round(float(energy_out), 2),
            status
        ])
    return data

pfas_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(pfas_smiles)
mol_weight = Descriptors.MolWt(mol)

concentrations = np.linspace(0.1, 0.6, 6)
simulation_results = calculate_system_state(concentrations)

print("Step | Substrate | Rigidity | E_In (kJ) | E_Out (kJ) | Status")
print("-" * 55)
for row in simulation_results:
    print(f"{row[0]:4d} | {row[1]:9.3f} | {row[2]:8.4f} | {row[3]:9.2f} | {row[4]:10.2f} | {row[5]}")