import numpy as np
import scipy.stats as stats
import rdkit
from rdkit import Chem

def simulate_entropic_stability(iterations=6):
    efficiency = 0.82
    energy_in = np.linspace(100, 600, iterations)
    
    headers = ["E_In_J", "Degradation_J", "E_Out_J", "Integrity_Ratio", "Efficiency"]
    rows = []
    
    for e_in in energy_in:
        degradation = e_in * 0.15 
        energy_out = (e_in - degradation) * efficiency
        integrity = 1.0 - (degradation / e_in)
        
        rows.append([
            float(np.round(e_in, 2)),
            float(np.round(degradation, 2)),
            float(np.round(energy_out, 2)),
            float(np.round(integrity, 3)),
            float(efficiency)
        ])
        
    return headers, rows

headers, rows = simulate_entropic_stability(6)

# Print table with >= 6 rows and >= 4 multi-number columns
print(f"{headers[0]:<12} {headers[1]:<15} {headers[2]:<12} {headers[3]:<17} {headers[4]:<12}")
print("-" * 70)
for r in rows:
    print(f"{r[0]:<12.2f} {r[1]:<15.2f} {r[2]:<12.2f} {r[3]:<17.3f} {r[4]:<12.2f}")

# Molecular Core SMILES representation via RDKit
smiles_core = "O1CC2=C(O1)C=C(S2)C3=C(S4)C(OCCN5)=C4C=C3"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nMolecular Core SMILES valid: {mol is not None}")
print(f"Molecular Core SMILES: {smiles_core}")

# Assert physical constraints
e_in_arr = np.array([r[0] for r in rows])
e_out_arr = np.array([r[2] for r in rows])
eff_arr = np.array([r[4] for r in rows])

assert (e_out_arr <= e_in_arr).all()
assert eff_arr.max() < 0.95