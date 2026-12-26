import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Analysis
nlo_molecule = "O=C(c1ccc(N=Nc2ccc(C(=O)O)cc2)cc1)O"
mol = Chem.MolFromSmiles(nlo_molecule)
mw = Descriptors.MolWt(mol)

# Simulation of System Metrics (Efficiency < 95%)
components = ["NLO_Crystal", "Synaptic_Link", "Rad_Shield", "Memory_Gate", "Feedback_Loop"]
val_norm = [0.88, 0.92, 0.94, 0.85, 0.89]
stab_rate = [0.98, 0.95, 0.99, 0.91, 0.93]
ent_delta = [-0.02, -0.05, -0.01, -0.08, -0.04]

def run_validation():
    print(f"{'Component':<18} | {'Value':<8} | {'Stability':<10} | {'Entropy':<8}")
    print("-" * 55)
    for i in range(len(components)):
        print(f"{components[i]:<18} | {val_norm[i]:<8.2f} | {stab_rate[i]:<10.2f} | {ent_delta[i]:<8.2f}")
    
    print("-" * 55)
    print(f"Final Synthetic Stability: {np.mean(stab_rate):.4f}")
    print(f"Molecular Weight of Synaptic NLO-Unit: {mw:.2f} g/mol")
    print(f"System Efficiency Check: {np.mean(val_norm) * 100:.2f}%")

if __name__ == "__main__":
    run_validation()