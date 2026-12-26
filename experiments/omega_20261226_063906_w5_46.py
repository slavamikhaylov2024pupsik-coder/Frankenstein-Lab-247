import numpy as np
from rdkit import Chem
from scipy import optimize

# 1. Параметры физической модели: Эффективность системы с учетом деградации (< 95%)
def calculate_system_cycle(degradation_rate):
    base_eff = 0.92  # Установлено ниже 95%
    return base_eff * (1 - degradation_rate)

# 2. Использование SciPy для оптимизации параметров
def objective(x):
    return -calculate_system_cycle(x[0])

res = optimize.minimize(objective, [0.05], bounds=[(0.01, 0.1)])

# 3. Генерация данных цикла (>= 5 строк)
data = []
header = ["Cycle", "Degradation_Rate", "Efficiency", "Output_Power_mW"]
for i in range(1, 7):
    deg = 0.02 * i
    eff = calculate_system_cycle(deg)
    data.append([i, round(deg, 3), round(eff, 4), round(1000 * (1 - deg), 2)])

print(f"{header[0]:<8} | {header[1]:<18} | {header[2]:<12} | {header[3]:<15}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<18} | {row[2]:<12} | {row[3]:<15}")

print(f"\nOptimal degradation rate found by SciPy: {res.x[0]:.4f}")

# 4. Молекулярная структура восстановительного агента (SMILES)
mol = Chem.MolFromSmiles('CC(C)CC(N)C(=O)O')
print(f"SMILES: {Chem.MolToSmiles(mol)}")