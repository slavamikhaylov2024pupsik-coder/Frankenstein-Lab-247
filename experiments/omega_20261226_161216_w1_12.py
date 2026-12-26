import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Параметры энтропийного цикла (Degradation-Resynthesis cycle)
# Замена pandas на numpy структурированный массив для вывода таблицы
data = np.array([
    (1, 120, 0.85, 0.78, 91.7),
    (2, 125, 0.88, 0.82, 93.1),
    (3, 130, 0.92, 0.87, 94.5),
    (4, 128, 0.90, 0.85, 94.4),
    (5, 122, 0.87, 0.80, 91.9),
    (6, 118, 0.84, 0.77, 91.6)
], dtype=[('ID', 'i4'), ('Entropy', 'i4'), ('Deg_k', 'f4'), ('Res_k', 'f4'), ('Eff', 'f4')])

print(f"{'ID':<5} {'Entropy':<10} {'Deg_k':<8} {'Res_k':<8} {'Eff':<8}")
for row in data:
    print(f"{row['ID']:<5} {row['Entropy']:<10} {row['Deg_k']:<8.2f} {row['Res_k']:<8.2f} {row['Eff']:<8.1f}")

# SMILES представления метастабильного полимера
smiles_monomer = "CSSCC(=O)OCC(=O)SCC"
mol = Chem.MolFromSmiles(smiles_monomer)
if mol:
    print(f"\nPolymetric Unit SMILES: {Chem.MolToSmiles(mol)}")
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")

# Проверка стабильности (Efficiency < 95%)
def calculate_stability(efficiency_array):
    return np.all(efficiency_array < 95.0)

print(f"\nSystem Stability Check: {calculate_stability(data['Eff'])}")