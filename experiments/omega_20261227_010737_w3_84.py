import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_paraconsistent_system():
    def system_ode(t, y):
        M, S, E = y
        dM = -0.5 * M + 1.2 * E * (1.0 - M) + 0.01 * np.sin(t)
        dS = 0.1 * S * (1.0 - S) - 0.05 * E
        dE = 0.2 * S - 0.15 * E * M
        return [dM, dS, dE]

    sol = solve_ivp(system_ode, [0, 50], [0.1, 0.8, 0.5], t_eval=np.linspace(0, 50, 10))
    
    smiles_list = [
        "c1ccc2c(c1)cc3ccc4cccc5c4c3c25", 
        "CC(=O)Oc1ccccc1C(=O)O", 
        "C1=CC=C(C=C1)O",
        "CCO",
        "CC(=O)O"
    ]
    
    header = f"{'Cycle_ID':<10} | {'SMILES':<30} | {'Mol_Weight':<12} | {'LogP':<8} | {'SOT_Prob':<10} | {'Efficiency_Pct':<15}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    
    for i, sm in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(sm)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        efficiency = float(78.5 + i * 2.1) # Below 95% threshold
        sot_prob = float(sol.y[0][i])
        
        row = f"{i + 1:<10} | {sm:<30} | {round(mw, 2):<12} | {round(logp, 2):<8} | {round(sot_prob, 4):<10} | {efficiency:<15}"
        print(row)

if __name__ == "__main__":
    simulate_paraconsistent_system()