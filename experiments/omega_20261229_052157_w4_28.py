import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.signal import find_peaks

def simulate_paraconsistent_cycle():
    time_steps = np.linspace(0, 100, 50)
    
    rigidity = np.clip(1.0 * np.exp(-0.03 * time_steps) + 0.2 * np.sin(time_steps / 5) + 0.5, 0, 1.5)
    fluidity = np.clip(1.2 * (1 - np.exp(-0.02 * time_steps)) + 0.2 * np.cos(time_steps / 5), 0, 1.5)
    
    contradiction = np.abs(rigidity - fluidity)
    paraconsistent_state = (rigidity + fluidity) / (1.0 + contradiction)
    
    smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C"]
    
    print(f"{'Step':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'Conflict':<10} | {'State':<10} | {'MW (Avg)':<10}")
    print("-" * 65)
    
    for i in range(len(time_steps)):
        if i % 10 == 0 or i == len(time_steps) - 1:
            mol = Chem.MolFromSmiles(smiles_list[i % len(smiles_list)])
            mw = Descriptors.MolWt(mol)
            print(f"{time_steps[i]:<6.1f} | {rigidity[i]:<10.4f} | {fluidity[i]:<10.4f} | {contradiction[i]:<10.4f} | {paraconsistent_state[i]:<10.4f} | {mw:<10.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()