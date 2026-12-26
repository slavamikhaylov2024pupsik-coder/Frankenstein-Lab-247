import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_nca_efficiency():
    steps = 10
    field_v = np.linspace(0.1, 5.0, steps)
    efficiency = 0.94 * np.exp(-0.05 * field_v) 
    
    header = f"{'Field_V':<10} | {'Efficiency':<12} | {'Lattice_State':<16} | {'Synaptic_Weight':<16} | {'Entropy_Dump':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        eff = efficiency[i]
        state = "Stable" if eff > 0.90 else "Amorphous_Shift"
        weight = round(eff * 100, 2)
        entropy = round(1 - eff, 4)
        
        print(f"{round(field_v[i], 2):<10} | {round(eff, 4):<12} | {state:<16} | {weight:<16} | {entropy:<12}")

simulate_nca_efficiency()

from rdkit import Chem
mol = Chem.MolFromSmiles("CN1[C@H]2CC[C@@H]1[C@H](OC(=O)[C@H](CO)c3ccccc3)C2")
print(f"\nValidated Molecule Scaffold: {Chem.MolToSmiles(mol)}")