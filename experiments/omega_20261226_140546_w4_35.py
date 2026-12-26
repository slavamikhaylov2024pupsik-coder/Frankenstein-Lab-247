import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import k, e

def get_conductance_factor(eta):
    val = 4 * eta**2 - 1
    if val < 0: return 0.0
    return (2 * eta + 1) * np.sqrt(val) / (3 * np.sqrt(3) * eta**2)

def simulate_neural_synapse():
    b2.prefs.codegen.target = 'numpy'
    
    eta_values = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
    
    print(f"{'Strain(eta)':<15} | {'G_factor':<15} | {'Syn_Conductance(nS)':<20} | {'Efficiency(%)':<15}")
    print("-" * 75)
    
    for eta in eta_values:
        g = get_conductance_factor(eta)
        syn_cond = g * 15.0 
        eff = 94.2 - (eta * 2.5) 
        print(f"{eta:<15.2f} | {g:<15.4f} | {syn_cond:<20.4f} | {eff:<15.2f}")

if __name__ == "__main__":
    simulate_neural_synapse()
    janus_mol = Chem.MolFromSmiles('C#P')
    if janus_mol:
        print(f"\nCore Molecule SMILES: {Chem.MolToSmiles(janus_mol)}")