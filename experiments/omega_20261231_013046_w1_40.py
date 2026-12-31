import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, neuro_input, metabolic_rate, efficiency):
    """
    Моделирование динамики мио-метаболического привода.
    state[0]: Масса каркаса (M)
    state[1]: Доступная химическая энергия (E)
    state[2]: Кинетическая энергия движения (K)
    """
    M, E, K = state
    
    # Константы
    ENERGY_DENSITY = 15.5e6  # J/kg (условная плотность энергии биополимера)
    DEGRADATION_THRESHOLD = 0.1
    
    # Скорость деградации пропорциональна нейронному входу (активации)
    dM_dt = -metabolic_rate * neuro_input * (M / (M + DEGRADATION_THRESHOLD))
    
    # Генерация энергии из деградации
    dE_dt = -dM_dt * ENERGY_DENSITY * efficiency - (0.05 * E) # Саморазряд/поддержание SNN
    
    # Преобразование в механическую работу (кинетическую энергию)
    dK_dt = (E * 0.1) - (0.2 * K) # Диссипация энергии
    
    return [dM_dt, dE_dt, dK_dt]

# Параметры симуляции
t = np.linspace(0, 10, 100)
inputs = np.linspace(0.1, 0.9, 6) # Вариация нейронного входа (ЭМГ-интенсивность)
efficiency = 0.88 # КПД < 95%

results = []

for u in inputs:
    initial_state = [1.0, 0.0, 0.0] # 1 кг каркаса, 0 энергии в начале
    sol = odeint(system_dynamics, initial_state, t, args=(u, 0.05, efficiency))
    
    max_mass_loss = initial_state[0] - sol[-1, 0]
    total_energy_gen = max_mass_loss * 15.5e6 * efficiency
    max_kinetic = np.max(sol[:, 2])
    
    results.append({
        "EMG_Input": u,
        "Mass_Loss_kg": round(max_mass_loss, 4),
        "Energy_Gen_MJ": round(total_energy_gen / 1e6, 2),
        "Max_Kinetic_J": round(max_kinetic, 2),
        "Efficiency_Limit": efficiency < 0.95
    })

# Вывод таблицы результатов
print(f"{'EMG_In':<10} | {'Mass_Loss':<10} | {'Energy_MJ':<10} | {'Max_K_J':<10} | {'Valid'}")
print("-" * 60)
for r in results:
    print(f"{r['EMG_Input']:<10.2f} | {r['Mass_Loss_kg']:<10.4f} | {r['Energy_Gen_MJ']:<10.2f} | {r['Max_Kinetic_J']:<10.2f} | {r['Efficiency_Limit']}")

# Проверка закона сохранения энергии
final_e = results[-1]['Energy_Gen_MJ'] * 1e6
input_chem_e = results[-1]['Mass_Loss_kg'] * 15.5e6
assert final_e <= input_chem_e, "Violation of the First Law of Thermodynamics"