import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: Жесткость (k) как функция энтропии (S)
def system_dynamics(steps=6):
    data = []
    for i in range(steps):
        stress = np.random.uniform(0.1, 0.9)
        # Параконсистентная логика: жесткость падает при деградации
        stiffness = 1.0 - (0.15 * i)
        fluidity = 0.05 + (0.12 * i)
        # Эффективность системы (ниже 95%)
        efficiency = 0.94 - (0.02 * i) 
        
        data.append({
            "Step": i,
            "Entropy_Level": round(0.1 * i, 2),
            "Rigidity_Index": round(stiffness, 3),
            "Fluidity_Index": round(fluidity, 3),
            "System_Efficiency": round(efficiency, 3),
            "Status": "Stable_Cycle" if i < 5 else "Phase_Transition"
        })
    return pd.DataFrame(data)

df = system_dynamics()
print(df.to_string(index=False))

# SMILES для полимерного линкера с динамической связью
# Пример: динамический мостик на основе обратимого дисульфидного обмена
smiles_linker = "SS(=O)(=O)CC1=CC=CC=C1"
print(f"\nTarget Molecule SMILES: {smiles_linker}")