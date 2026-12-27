import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Моделирование эффективности захвата ионов (Heavy Metal Adsorption)
ligand_smiles = "CC1=CCC(C(C1)C=C(C)C)O" 
mol = Chem.MolFromSmiles(ligand_smiles)
mw = Descriptors.MolWt(mol)

def simulate_efficiency(molarity_ppm):
    # Уравнение Ленгмюра для адсорбции
    q_max = 85.0
    k_l = 0.12
    return (q_max * k_l * molarity_ppm) / (1 + k_l * molarity_ppm)

concentrations = [10, 25, 50, 100, 200, 500]
efficiencies = [simulate_efficiency(c) for c in concentrations]
stability = [0.82, 0.85, 0.88, 0.91, 0.93, 0.94]

# Вывод таблицы без использования pandas
header = f"{'Conc_PPM':<12} | {'Efficiency_%':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for c, e, s in zip(concentrations, efficiencies, stability):
    print(f"{c:<12} | {e:<12.2f} | {s:<10.2f}")

# Проверка: Эффективность не должна превышать 95%
assert max(efficiencies) < 95.0, "Physical saturation limit exceeded"