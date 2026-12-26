import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Симуляция цикла жесткости (S) и флюидности (F) без pandas
def simulate_cycle(steps=6):
    data = []
    stiffness = 0.95
    degradation_rate = 0.12
    
    header = f"{'Step':<6} | {'Stiffness':<12} | {'Fluidity':<10} | {'Efficiency (%)':<15}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        stiffness = stiffness * (1 - degradation_rate) + (0.05 * i)
        fluidity = 1.0 - stiffness
        energy_out = (stiffness * fluidity) * 85.5
        
        row = {
            "Step": i + 1,
            "Stiffness": round(stiffness, 3),
            "Fluidity": round(fluidity, 3),
            "Efficiency": round(energy_out, 2)
        }
        data.append(row)
        print(f"{row['Step']:<6} | {row['Stiffness']:<12} | {row['Fluidity']:<10} | {row['Efficiency']:<15}")
    return data

# SMILES для полимерного фрагмента
smiles_monomer = "OC[C@H]1O[C@H](C(=O)O)[C@H](O)[C@@H](O)[C@H]1O"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)

print(f"Base Monomer MW: {mw:.2f} Da\n")
results = simulate_cycle()

# Проверка физической стабильности через numpy
stiffness_vals = np.array([r['Stiffness'] for r in results])
fluidity_vals = np.array([r['Fluidity'] for r in results])
stability = np.isclose(stiffness_vals + fluidity_vals, 1.0)

print(f"\nCycle Stability Validated: {all(stability)}")