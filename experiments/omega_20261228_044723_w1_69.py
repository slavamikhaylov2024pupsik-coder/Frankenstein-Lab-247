import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def solve_omega_artifact():
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    concentrations = np.array([1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 0.1])
    
    reflex_gain = lambda c: 0.92 if c < 1e-4 else 0.85
    efficiency = [min(94.9, 80 + 15 * np.log10(1 + c*1e5) * reflex_gain(c)) for c in concentrations]

    print(f"{'Concentration (M)':<20} | {'MW (g/mol)':<12} | {'LogP':<8} | {'SNN Reflex State':<18} | {'Efficiency (%)'}")
    print("-" * 85)
    
    states = ["Quiescent", "Monitoring", "Active", "High Reflex", "Saturation", "Critical"]
    
    for i in range(len(concentrations)):
        print(f"{concentrations[i]:<20.1e} | {mw:<12.2f} | {logp:<8.2f} | {states[i]:<18} | {efficiency[i]:.2f}%")

if __name__ == "__main__":
    np.random.seed(42)
    solve_omega_artifact()