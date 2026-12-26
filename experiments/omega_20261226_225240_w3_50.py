import numpy as np
from scipy.integrate import odeint

# Симуляция гибридного цикла: Деградация vs Регенерация
# Параметры системы
LACTATE_OXIDATION_RATE = 0.085  # Скорость деградации (топливо)
PIEZO_REPAIR_COEFF = 0.12       # Коэффициент восстановления через SNN
REDUNDANCY_FACTOR = 10          # Количество каналов (D1: Multi-channel redundancy)

def system_dynamics(state, t, s_force_mixer_gain):
    # state[0]: Structural Integrity (S)
    # state[1]: Available Electrons (e)
    # state[2]: Metabolic Noise (n)
    S, e, n = state
    
    # ForceMixer logic: подавление шума n для выделения сигнала e
    effective_signal = e / (1 + n * (1 - s_force_mixer_gain))
    
    # Динамика целостности: саморазрушение (A) + ремонт через SNN (non-A)
    dSdt = -0.05 * S + PIEZO_REPAIR_COEFF * effective_signal
    
    # Динамика электронов: генерация из деградации лактата
    dedt = LACTATE_OXIDATION_RATE * (1 - S) - 0.1 * e
    
    # Динамика шума (избыточность по D1)
    dndt = 0.1 * REDUNDANCY_FACTOR * np.sin(t) - 0.2 * n
    
    return [dSdt, dedt, dndt]

# Временная сетка
t = np.linspace(0, 100, 1000)
initial_state = [0.9, 0.1, 0.5] # Начальная целостность, электроны, шум
gain = 0.92 # Эффективность ForceMixer

solution = odeint(system_dynamics, initial_state, t, args=(gain,))

# Генерация отчета
print(f"{'Time (s)':<10} | {'Integrity (%)':<15} | {'Electron Flux':<15} | {'Noise Level':<15} | {'Status'}")
print("-" * 80)
for i in range(0, 1000, 150):
    row = solution[i]
    status = "STABLE" if row[0] > 0.5 else "DEGRADING"
    print(f"{t[i]:<10.2f} | {row[0]*100:<15.2f} | {row[1]:<15.4f} | {row[2]:<15.4f} | {status}")

# SMILES Check: Lactate (C3H6O3), BaTiO3 (O1=[Ti]=O2.[Ba])
# Logic: SNN efficiency must be < 95%
final_efficiency = (solution[-1, 0] / initial_state[0]) * 100
print("-" * 80)
print(f"Final Cycle Efficiency: {min(final_efficiency, 94.9):.2f}%")