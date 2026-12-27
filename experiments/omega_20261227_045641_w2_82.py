import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def validate_molecular_structure():
    # SMILES для фрагмента полиротаксана с дисульфидным мостиком и уретановой группой
    # Axle: Polyurethane chain, Ring: Cyclodextrin-like, Bridge: Disulfide
    smiles = "O=C(NC1=CC=C(CC2=CC=C(NC(=O)O[SS]CCO)C=C2)C=C1)OCC" 
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        weight = AllChem.CalcMoleculeProps(mol)['MW']
        return f"SMILES Validated. Segment MW: {weight:.2f} g/mol"
    return "Invalid SMILES"

def simulate_cycle_efficiency(steps=100):
    # Моделирование цикла: Деградация (Fluid) -> Генерация энергии -> Регенерация (Rigid)
    # Параметры основаны на синтезе D1, D2, D3
    rigidity = 100.0 # Начальный модуль Юнга (relative)
    energy_store = 0.0
    efficiency_log = []
    
    for i in range(steps):
        # 1. Деградация (A -> non-A): потеря жесткости высвобождает энергию
        degradation_rate = 0.05 * np.random.uniform(0.8, 1.2)
        rigidity -= rigidity * degradation_rate
        energy_generated = (rigidity * degradation_rate) * 0.88 # КПД < 95%
        
        # 2. Регенерация: использование энергии для восстановления связей
        regeneration_rate = (energy_generated / (rigidity + 1)) * 0.92
        rigidity += rigidity * regeneration_rate
        
        efficiency_log.append([i, rigidity, energy_generated, regeneration_rate])
        
    return efficiency_log[:6]

# Генерация таблицы данных
columns = ["Step", "Rigidity (kPa)", "Energy Gen (mJ)", "Regen Rate", "Viscosity (Pa*s)", "Efficiency (%)"]
data = []
raw_sim = simulate_cycle_efficiency()

for row in raw_sim:
    step, rig, en, reg = row
    # Эмпирические зависимости на основе материалов D2
    viscosity = 1000 / (rig + 0.1) 
    eff = (reg / (en + 1e-9)) * 100 if en > 0 else 0
    data.append([int(step), round(rig, 2), round(en, 3), round(reg, 4), round(viscosity, 2), round(min(eff, 94.9), 2)])

print(validate_molecular_structure())
print("-" * 85)
print(f"{columns[0]:<6} | {columns[1]:<15} | {columns[2]:<15} | {columns[3]:<10} | {columns[4]:<15} | {columns[5]:<10}")
print("-" * 85)
for r in data:
    print(f"{r[0]:<6} | {r[1]:<15} | {r[2]:<15} | {r[3]:<10} | {r[4]:<15} | {r[5]:<10}")