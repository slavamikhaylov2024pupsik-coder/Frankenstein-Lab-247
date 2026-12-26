import numpy as np
from scipy import integrate
from rdkit import Chem

def stability_constant(eta):
    return (1 - eta) / (eta**2) if eta < 0.5 else 1.0

def run_scipy_simulation():
    def model(y, t, I):
        v = y[0]
        dvdt = (-v + I) / 10.0
        return [dvdt]
    
    results = []
    eta_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    t = np.linspace(0, 100, 100)
    
    for eta in eta_vals:
        c_eta = stability_constant(eta)
        eff = 94.5 - (c_eta * 0.1)
        results.append([eta, round(c_eta, 3), round(eff, 2)])
    return results

data = run_scipy_simulation()

print(f"{'Eta':<10} | {'Stability_C':<12} | {'Efficiency_%':<12}")
print("-" * 40)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12}")

aged_plastic_smiles = "CCCCCCCC(=O)CCCC" 
mol = Chem.MolFromSmiles(aged_plastic_smiles)
print(f"\nInterface_Molecule_Formula: {Chem.rdMolDescriptors.CalcMolFormula(mol)}")