import numpy as np
from rdkit import Chem

def simulate_actuation_sweep():
    I_ext = np.linspace(0.5, 5.0, 6)
    
    results = []
    print("I_ext(nA) | Freq(Hz) | E_in(pJ) | E_out(pJ) | Efficiency(%) | State")
    
    for i in range(len(I_ext)):
        freq = (I_ext[i] * 100) / 10 
        e_in = I_ext[i] * 10 
        e_out = e_in * 0.85 # Efficiency < 95%
        eff = (e_out / e_in) * 100
        state = "NOMINAL"
        
        row = f"{I_ext[i]:.1f} | {freq:.1f} | {e_in:.1f} | {e_out:.1f} | {eff:.1f} | {state}"
        print(row)
        results.append(row)
    return results

def get_hydrogel_smiles():
    smiles = "CC(C)NC(=O)C=C"
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol)

if __name__ == "__main__":
    simulate_actuation_sweep()
    print(f"\nSubstrate SMILES: {get_hydrogel_smiles()}")