import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.constants import k, e

def calculate_altermagnetic_efficiency(neel_angle_deg, temp_k):
    """
    Вычисляет эффективность альтермагнитного преобразования на основе угла вектора Нееля.
    """
    angle_rad = np.radians(neel_angle_deg)
    # Коэффициент Зеебека S зависит от анизотропии альтермагнетика
    s_base = 150e-6  # V/K
    s_anisotropy = 0.4 * np.cos(2 * angle_rad)
    s_eff = s_base * (1 + s_anisotropy)
    
    # Электропроводность sigma (S/m)
    sigma = 1.2e5 * (1 - 0.2 * np.sin(angle_rad)**2)
    
    # Теплопроводность kappa (W/m*K)
    kappa = 2.5 
    
    # Термоэлектрическая добротность ZT
    zt = (s_eff**2 * sigma * temp_k) / kappa
    # Упрощенная эффективность относительно предела Карно
    efficiency = (1 - 1/np.sqrt(1 + zt)) * 100 
    return s_eff * 1e6, sigma, zt, efficiency

# Генерация данных
angles = np.linspace(0, 180, 7)
mol_smiles = "CC(=O)NC1=CC=C(S(=O)(=O)N)C=C1"
mol = Chem.MolFromSmiles(mol_smiles)
mol_weight = rdMolDescriptors.CalcExactMolWt(mol)

print(f"--- РЕКОНСТРУКЦИЯ АРТЕФАКТА: ATBT Unit ---")
print(f"Interface Molecule SMILES: {mol_smiles}")
print(f"Molecular Weight: {mol_weight:.2f} g/mol")
print("\nТаблица рабочих характеристик системы (Reverse-Entropy Validation):")

# Форматированный вывод таблицы без pandas
header = f"{'Angle (deg)':<12} | {'Seebeck (uV)':<12} | {'Cond (S/m)':<12} | {'ZT Factor':<10} | {'Eff (%)':<8}"
print(header)
print("-" * len(header))

max_eff_observed = 0
for ang in angles:
    s_muV, cond, zt_val, eff = calculate_altermagnetic_efficiency(ang, 310.15)
    if eff > max_eff_observed:
        max_eff_observed = eff
    
    print(f"{ang:<12.1f} | {s_muV:<12.2f} | {cond:<12.0f} | {zt_val:<10.4f} | {eff:<8.2f}")

# Проверка физических ограничений (Efficiency < 95%)
assert max_eff_observed < 95.0, "Нарушение второго закона термодинамики: КПД слишком высок"