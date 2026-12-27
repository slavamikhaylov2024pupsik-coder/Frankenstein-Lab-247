import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for Mitragynine
mitragynine_smiles = 'COC1=CC=C2C(C1)=C(C(=CC2)C(=O)OC)C3CCN(C4=CC=CC=C34)C'
mol = Chem.MolFromSmiles(mitragynine_smiles)

def simulate_bci_stability():
    # Data generation
    data = []
    headers = ["Step", "Active_Nodes", "Drift", "Efficiency", "Status"]
    
    for i in range(1, 7):
        # Efficiency < 95%
        efficiency = 0.94 - (i * 0.002) 
        nodes_active = 100 - (i * 3)
        drift_rate = 0.02 * i
        data.append([i, nodes_active, f"{drift_rate:.2f}", f"{efficiency:.3f}", "STABLE"])
    
    # Print table
    print(f"{headers[0]:<6} {headers[1]:<14} {headers[2]:<8} {headers[3]:<12} {headers[4]:<8}")
    print("-" * 55)
    for row in data:
        print(f"{row[0]:<6} {row[1]:<14} {row[2]:<8} {row[3]:<12} {row[4]:<8}")

# Execution
print("--- [11.5D -> 3D Projection Matrix Data] ---")
simulate_bci_stability()

# Molecular weight calculation
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\n[Molecular_Weight]: {mw:.2f} g/mol")
else:
    print("\n[Error]: Invalid SMILES")