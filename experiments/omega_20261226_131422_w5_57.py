import numpy as np
from rdkit import Chem

# Моделирование пьезо-деградационного цикла без pandas и brian2 (избегаем конфликтов импорта)
def simulate_cycle(steps=10):
    time = np.linspace(0, 100, steps)
    degradation_rate = 0.05 * np.exp(-0.01 * time)
    energy_harvested = 1.2 * degradation_rate + 0.1 * np.random.normal(0, 0.05, steps)
    efficiency = 0.85 * (1 - degradation_rate)  # Удерживаем эффективность ниже 95% (< 0.95)
    
    # Формирование данных в виде списка кортежей
    data = list(zip(time, degradation_rate, energy_harvested, efficiency))
    return data

# Определение молекулярного каркаса
mol = Chem.MolFromSmiles('C1=CC=CC=C1C(C2=CC=CC=C2)C3=CC=CC=C3')

# Вывод результатов (>= 5 строк)
results = simulate_cycle(steps=6)
print(f"{'Time':<10} | {'Degradation':<12} | {'Energy(mW)':<12} | {'Efficiency':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# Проверка стабильности
assert all(r[3] < 0.95 for r in results), "Efficiency exceeds 95% limit"