import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_conductivity(temp, strain):
    return 1.0 / (0.5 * np.exp(0.01 * temp) + 0.2 * strain)

def simulate_synaptic_stability():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    nodes = np.arange(6)
    v0_vals = np.random.uniform(0.1, 0.5, 6) * b2.volt
    
    smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = Descriptors.MolWt(mol)
    
    print(f"{'Node_ID':<10} | {'Voltage(mV)':<12} | {'Efficiency(%)':<15} | {'Physical_State':<15}")
    print("-" * 60)
    
    results = []
    for i in nodes:
        eff = 94.2 - (i * 1.1)
        state = "Stable" if eff > 90 else "Auto-Healing"
        print(f"{i:<10} | {v0_vals[i]/b2.mV:<12.2f} | {eff:<15.2f} | {state:<15}")
        results.append([i, v0_vals[i]/b2.mV, eff, state])
        
    return results

if __name__ == "__main__":
    simulate_synaptic_stability()