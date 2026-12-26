import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_spin_bio_interface():
    gamma = 1.76e11
    c = 3e8
    twist_angles = np.array([1.1, 2.5, 5.0, 10.0, 15.0, 20.0])
    spin_current_density = 1.5e5
    
    results = []
    for angle in twist_angles:
        flattening_factor = 1.0 / (np.sin(np.radians(angle)) + 0.1)
        polarization = (gamma / c) * spin_current_density * flattening_factor
        base_efficiency = 0.45
        degradation_rate = base_efficiency + (0.4 * (1 - np.exp(-polarization * 1e-3)))
        energy_cons = 15.5 + (angle * 0.85)
        
        results.append({
            "Angle": angle,
            "Pol_nC": round(polarization * 1e9, 4),
            "Deg_Rate": round(degradation_rate * 100, 2),
            "Energy": round(energy_cons, 2),
            "Viability": round(92.0 - (angle * 0.3), 2),
            "Efficiency": round(degradation_rate * 88.4, 2)
        })
    return results

data = simulate_spin_bio_interface()

print(f"{'Angle':<10} | {'Pol_nC':<12} | {'Deg_Rate':<10} | {'Energy':<8} | {'Viability':<10} | {'Efficiency':<10}")
print("-" * 80)
for row in data:
    print(f"{row['Angle']:<10} | {row['Pol_nC']:<12} | {row['Deg_Rate']:<10} | {row['Energy']:<8} | {row['Viability']:<10} | {row['Efficiency']:<10}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
print(f"\nTarget Molecule (SMILES): {pfoa_smiles}")
print(f"Molecular Weight: {Descriptors.MolWt(Chem.MolFromSmiles(pfoa_smiles)):.2f} g/mol")