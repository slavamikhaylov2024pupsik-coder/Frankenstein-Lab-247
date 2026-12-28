import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_bsaf_efficiency():
    np.random.seed(42)
    data = []
    headers = ["Cycle", "Input_ppm", "Catalytic_Rate", "Efficiency_pct", "Status"]
    
    for i in range(6):
        flux = np.random.uniform(0.5, 0.9)
        # Efficiency capped below 95%
        efficiency = flux * (1 - 0.05 * np.random.rand())
        row = [
            i + 1,
            round(100 * flux, 2),
            round(0.82 + (i * 0.01), 2),
            round(efficiency * 100, 2),
            "STABLE" if efficiency > 0.7 else "CRITICAL"
        ]
        data.append(row)
    return headers, data

core_molecule = "C1=CC=C(C=C1)N2C=C(N=N2)C3=CC=CC=C3" 
mol = Chem.MolFromSmiles(core_molecule)

headers, results = simulate_bsaf_efficiency()
print("BSAF PERFORMANCE METRICS:")
print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<15} {headers[3]:<15} {headers[4]:<10}")
for row in results:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<15} {row[3]:<15} {row[4]:<10}")

print(f"\nCORE MECHANISM SMILES: {core_molecule}")
print(f"Molecular weight: {Descriptors.MolWt(mol):.2f}")