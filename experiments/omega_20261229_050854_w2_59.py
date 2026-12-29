import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, conversion_eff, degradation_rate, toxin_input):
    """
    Модель динамики жесткости био-бетонной структуры.
    Rigidity (R) и Pollutant Concentration (P).
    """
    R, P = state
    # dP/dt: приток токсинов минус их переработка
    dPdt = toxin_input - (conversion_eff * R * P)
    # dRdt: синтез новой структуры из токсинов минус естественная деградация
    dRdt = (conversion_eff * R * P) * 0.4 - (degradation_rate * R)
    return [dRdt, dPdt]

# Параметры системы
t = np.linspace(0, 100, 10)
conversion_efficiency = 0.82  # Эффективность < 95%
natural_degradation = 0.05
toxin_inflow = 1.5
initial_state = [10.0, 5.0] # Начальная жесткость и концентрация токсинов

# Решение системы уравнений
solution = odeint(system_dynamics, initial_state, t, 
                  args=(conversion_efficiency, natural_degradation, toxin_inflow))

rigidity = solution[:, 0]
pollutant = solution[:, 1]
entropy_prod = 1 - (rigidity / (np.max(rigidity) + 1))
status = np.where(rigidity > 15, 'Stable_Growth', 'Initializing')

# Вывод таблицы
print("--- СИМУЛЯЦИЯ СТАБИЛЬНОГО ЦИКЛА (Rigid & Fluid) ---")
header = f"{'Time_Day':<12} {'Rigidity_GPa':<15} {'Pollutant_mgL':<15} {'Efficiency_Pct':<16} {'Entropy':<10} {'Status':<15}"
print(header)
print("-" * len(header))

for i in range(len(t)):
    row = f"{t[i]:<12.2f} {rigidity[i]:<15.4f} {pollutant[i]:<15.4f} {conversion_efficiency*100:<16.1f} {entropy_prod[i]:<10.4f} {status[i]:<15}"
    print(row)

# Проверка физического условия paraconsistent_fusion
if rigidity[-1] > rigidity[0]:
    print("\n[SUCCESS] Противоречие разрешено: Деградация токсинов питает структурную прочность.")
else:
    print("\n[FAILURE] Система коллапсировала.")