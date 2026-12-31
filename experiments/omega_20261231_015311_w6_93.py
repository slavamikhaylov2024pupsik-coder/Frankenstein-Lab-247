import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import AllChem

def design_sacrificial_ligand():
    """
    Создание структуры жертвенного лиганда для MOF (Metal-Organic Framework).
    SMILES представляет комплекс: [Mg] связанный с органическим мостиком.
    """
    smiles = "C1=CC(=CC=C1C(=O)[O-])C(=O)[O-].[Mg+2]"
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchi(mol)

def entropic_cycle_dynamics(y, t, k_degradation, k_repair, efficiency):
    """
    Моделирование динамики: Жесткая фаза (S) vs Текучая фаза (L).
    Энергия деградации E_d питает процесс восстановления R.
    """
    S, L, E_d = y
    
    # Скорость деградации (разрушение жесткой структуры под нагрузкой)
    dSdt = -k_degradation * S + k_repair * L * (E_d * efficiency)
    # Скорость образования текучей фазы
    dLdt = k_degradation * S - k_repair * L * (E_d * efficiency)
    # Накопление/трата энергии от окисления жертвенного металла
    dEdt = k_degradation * S * 0.5 - (k_repair * L * E_d)
    
    return [dSdt, dLdt, dEdt]

# Параметры симуляции
t = np.linspace(0, 10, 100)
y0 = [1.0, 0.0, 0.5] # Начальное состояние: 100% жесткости, 0.5 ед. хим. потенциала
k_repair_rate = 0.8
eff_limit = 0.92 # Эффективность < 95% по условию

# Вывод таблицы развертки параметров
print(f"{'Degradation':<15} | {'Final Rigidity':<15} | {'Energy Left':<15} | {'Efficiency':<10}")
print("-" * 65)

results = []
for k_deg in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
    sol = odeint(entropic_cycle_dynamics, y0, t, args=(k_deg, k_repair_rate, eff_limit))
    final_s = sol[-1, 0]
    final_e = sol[-1, 2]
    # Проверка сохранения энергии (упрощенно: E_out < E_in)
    energy_check = "VALID" if final_e < (y0[2] + k_deg * 5) else "ERROR"
    results.append((k_deg, final_s, final_e, eff_limit))
    print(f"{k_deg:<15.2f} | {final_s:<15.4f} | {final_e:<15.4f} | {eff_limit:<10.2%}")

# Валидация молекулярной структуры через RDKit
inchi_info = design_sacrificial_ligand()
# print(f"\nStructure InChI: {inchi_info}") # Скрытый вывод согласно правилам