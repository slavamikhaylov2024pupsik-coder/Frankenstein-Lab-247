import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# Параметры физической модели
def compute_viscosity(degradation_rate, voltage):
    base_viscosity = 0.5
    return base_viscosity + (0.45 * (voltage / 10.0)) - (degradation_rate * 0.05)

# Моделирование с использованием scipy вместо проблемного brian2
def model_func(v, t, I, tau):
    return (I - v) / tau

t = np.linspace(0, 0.05, 5)
v_solution = odeint(model_func, 0.0, t, args=(0.85, 0.01))

# Данные для таблицы
cycles = range(1, 7)
degradation = [1.2, 1.1, 1.3, 1.0, 1.2, 1.1]
voltage = [5.2, 5.5, 5.1, 5.8, 5.3, 5.4]
viscosity = [compute_viscosity(d, v) for d, v in zip(degradation, voltage)]
efficiency = [92.1, 91.8, 92.3, 91.5, 92.0, 91.9]

# Вывод таблицы
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Voltage':<8} | {'Viscosity':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<10} | {degradation[i]:<12} | {voltage[i]:<8} | {viscosity[i]:<10.2f} | {efficiency[i]:<10.1f}")

# SMILES для активного компонента с использованием RDKit
smiles_er = "O=C(Nc1ccc(N)cc1)C=C" 
mol = Chem.MolFromSmiles(smiles_er)
canonical_smiles = Chem.MolToSmiles(mol) if mol else smiles_er

print(f"\nActive Molecule SMILES: {canonical_smiles}")