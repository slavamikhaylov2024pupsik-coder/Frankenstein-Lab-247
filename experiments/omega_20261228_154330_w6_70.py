import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_system():
    N = 6
    tau_vals = np.linspace(5, 50, N)
    sigma_vals = np.random.uniform(0.1, 0.5, N)
    
    # Efficiency < 95% constraint: (1 - (s/2.0)) * 0.94 ensures max ~90%
    efficiency = [((1 - (s / 2.0)) * 0.94) for s in sigma_vals]
    stability = [((t / 50.0) * 0.92) for t in tau_vals]
    
    header = f"{'ID':<5} | {'Tau(ms)':<10} | {'Sigma':<10} | {'Eff(%)':<10} | {'Stab(%)':<10} | {'State':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(N):
        eff_pct = efficiency[i] * 100
        stab_pct = stability[i] * 100
        state = 'Rigid' if efficiency[i] > 0.8 else 'Fluid'
        print(f"{i+1:<5} | {tau_vals[i]:<10.2f} | {sigma_vals[i]:<10.4f} | {eff_pct:<10.2f} | {stab_pct:<10.2f} | {state:<10}")

if __name__ == "__main__":
    smiles = "C1=CC=NC=1-C(=O)NC(CC2=CC=CC=C2)C(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    print(f"Scaffold SMILES: {smiles}")
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")
    print("-" * 60)
    simulate_degradation_system()