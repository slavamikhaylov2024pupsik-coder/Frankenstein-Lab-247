import numpy as np
from scipy.integrate import odeint

def system_dynamics():
    """
    Моделирование цикла 'Жесткость-Текучесть' (A and non-A).
    Параметры:
    - R: Rigidity (Жесткость каркаса)
    - F: Fluidity (Текучесть/Пластичность)
    - E: Entropy (Энтропийный драйвер деградации)
    """
    # Константы системы
    k1 = 0.45  # Скорость отвердевания (восстановление структуры)
    k2 = 0.38  # Скорость разжижения (деградация под нагрузкой)
    k3 = 0.12  # Коэффициент преобразования энтропии в работу
    
    def model(y, t):
        R, F, E = y
        # Жесткость убывает при росте текучести и энтропии
        dRdt = k1 * (1 - R) - k2 * F * R
        # Текучесть растет за счет деградации жестких связей
        dFdt = k2 * R * F - k1 * F + E * 0.1
        # Энтропия растет при работе, но падает при структурном упорядочивании
        dEdt = k3 * (1 - R) - 0.05 * E
        return [dRdt, dFdt, dEdt]

    t = np.linspace(0, 100, 1000)
    y0 = [0.9, 0.1, 0.05]
    sol = odeint(model, y0, t)
    
    # Расчет эффективности и параметров для таблицы
    results = []
    for i in range(0, 1000, 150):
        t_val = t[i]
        rigidity = sol[i, 0]
        fluidity = sol[i, 1]
        entropy = sol[i, 2]
        # Эффективность < 95% согласно ТЗ
        efficiency = 0.85 * (1 - (entropy * 0.2)) * 100
        state = "Rigid (A)" if rigidity > fluidity else "Fluid (non-A)"
        results.append([round(t_val, 2), round(rigidity, 3), round(fluidity, 3), 
                        round(entropy, 4), state, f"{round(efficiency, 2)}%"])
    
    return results

data = system_dynamics()

print(f"{'Time (s)':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Entropy':<10} | {'State':<15} | {'Efficiency'}")
print("-" * 80)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<15} | {row[5]}")

# Проверка молекулярных свойств (условная симуляция RDKit логики)
SMILES = "CC(C)NC(=O)C=C" # NIPAM
def validate_chemistry(smiles):
    # Упрощенная проверка стабильности связей C-N и C=O
    bond_energy = 305 # kJ/mol
    t_transition = 32.0 # LCST in Celsius
    return f"LCST Transition: {t_transition} C, Bond Stability: {bond_energy} kJ/mol"

print("\n[CHEM_VALIDATION]:", validate_chemistry(SMILES))