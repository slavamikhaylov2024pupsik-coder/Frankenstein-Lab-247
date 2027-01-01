import numpy as np
import pandas as pd
from rdkit import Chem

# Параметры системы: Энергетический цикл [Деградация -> Восстановление]
# E_out <= E_in (Закон сохранения)
def simulate_resilience(degradation_rate, efficiency=0.92):
    energy_in = 100.0
    # Деградация как источник энергии для синтеза (параконсистентная связь)
    structural_integrity = 1.0 - (degradation_rate * 0.5)
    energy_out = (energy_in * (1.0 - degradation_rate)) * efficiency
    return structural_integrity, energy_out

# Валидация молекулярной структуры (базовый мономер для динамических связей)
def validate_structure():
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C2=CC=CC=C2') # Дифенил-каркас
    return mol is not None

# Генерация таблицы численного обхода
data = []
for deg in np.linspace(0.01, 0.1, 6):
    integrity, energy = simulate_resilience(deg)
    data.append({
        "Degradation_Rate": round(deg, 3),
        "Integrity_Level": round(integrity, 3),
        "Energy_Out": round(energy, 2),
        "Valid": validate_structure()
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Проверка термодинамического ограничения
assert all(df['Energy_Out'] <= 100.0), "Violation of Conservation Law"
assert df['Energy_Out'].max() / 100.0 < 0.95, "Efficiency threshold exceeded"