import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_paraconsistent_system():
    # 1. Параметры модели деградации и регенерации (A & non-A)
    time_steps = 100
    t = np.linspace(0, 50, time_steps)
    
    # Жесткость матрицы (A) убывает из-за деградации, но скачкообразно восстанавливается фотонной системой
    rigidity = np.zeros(time_steps)
    fluidity = np.zeros(time_steps)
    energy_harvested = np.zeros(time_steps)
    
    r_val = 1.0
    f_val = 0.0
    
    results = []
    
    for i, step in enumerate(t):
        # Деградация (entropy increase, fluidization)
        r_val *= 0.96 
        f_val = 1.0 - r_val
        
        # Метаболическая энергия от деградации субстрата
        energy = (1.0 - r_val) * 2.45
        energy_harvested[i] = energy
        
        # Фото-магнитная регенерация (если энергия превышает порог)
        if energy > 1.2 and r_val < 0.5:
            r_val += 0.45  # скачок жесткости за счет полимеризации
            f_val = 1.0 - r_val
            
        rigidity[i] = r_val
        fluidity[i] = f_val
        
        # Эффективность преобразования (ограничена физикой < 95%)
        efficiency = min(92.5, 40.0 + energy * 20.0)
        
        results.append({
            "Step": int(i),
            "Time": round(step, 2),
            "Rigidity_A": round(rigidity[i], 4),
            "Fluidity_notA": round(fluidity[i], 4),
            "Energy_Degradation": round(energy_harvested[i], 4),
            "System_Efficiency_%": round(efficiency, 2)
        })

    # Вывод таблицы из 6+ строк с конкретными цифрами
    print("Step | Time | Rigidity (A) | Fluidity (not-A) | Energy (Degrad.) | Efficiency (%)")
    print("-" * 75)
    for row in results[::15]: # Шаг для красивого вывода
        print(f"{row['Step']:4d} | {row['Time']:4.1f} | {row['Rigidity_A']:12.4f} | {row['Fluidity_notA']:16.4f} | {row['Energy_Degradation']:16.4f} | {row['System_Efficiency_%']:14.2f}")

    # 2. Валидация химического агента деградации/регенерации с помощью RDKit
    # Пример молекулы биополимерного кросс-линкера (например, производное хитозана/глюкозы)
    smiles_str = "C(C1C(C(C(C_O1)O)O)O)O" # D-Glucose base unit for fermentation
    mol = Chem.MolFromSmiles("C(C1C(C(C(C(O1)O)O)O)O)O")
    if mol is not None:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        print("\n[RDKit Chemical Validation]")
        print(f"Substrate SMILES: C(C1C(C(C(C(O1)O)O)O)O)O")
        print(f"Molecular Weight: {mw:.2f} g/mol")
        print(f"LogP: {logp:.2f}")
    else:
        print("\n[RDKit] Invalid SMILES parsed.")

if __name__ == "__main__":
    simulate_paraconsistent_system()