import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# Симуляция Гальванической Нейронной Решетки (SCA)
# Параметры: деградация массы преобразуется в энергию для спайков SNN

class GalvanicSNN:
    def __init__(self, initial_mass, efficiency):
        self.mass = initial_mass  # в граммах (Fe)
        self.efficiency = efficiency  # КПД < 0.95
        self.faraday_const = 96485  # C/mol
        self.molar_mass_fe = 55.84  # g/mol
        self.voltage = 1.2  # Номинальное напряжение ячейки (V)
        self.energy_stored = 0
        
    def calculate_energy_density(self, mass_delta):
        moles = mass_delta / self.molar_mass_fe
        joules = 2 * self.faraday_const * self.voltage * moles * self.efficiency
        return joules

def model_system(state, t, params):
    mass, energy = state
    k, target_power = params
    
    dm_dt = -k * (1.0 + np.sin(t))
    de_dt = (2 * 96485 * 1.2 * (-dm_dt) / 55.84) * 0.85 - target_power
    
    return [dm_dt, de_dt]

# Настройка симуляции
initial_mass = 100.0  # г
initial_energy = 0.0
t = np.linspace(0, 100, 10)
params = [0.05, 50.0]  # k, target_power (Watts)

# Решение
solution = odeint(model_system, [initial_mass, initial_energy], t)

# Сборка таблицы результатов без использования pandas
headers = ["Time (h)", "Mass (g)", "Energy (J)", "Activity State", "Eff (%)", "Integrity State"]
table_data = []

for i in range(len(t)):
    m_curr = solution[i, 0]
    e_curr = solution[i, 1]
    theoretical_max = (initial_mass - m_curr) * (2 * 96485 * 1.2 / 55.84)
    efficiency_check = (e_curr + (params[1] * t[i])) / (theoretical_max + 1e-9)
    
    time_val = round(t[i], 2)
    mass_val = round(m_curr, 4)
    energy_val = round(e_curr, 2)
    activity_state = "HIGH" if np.sin(t[i]) > 0 else "LOW"
    eff_val = round(min(efficiency_check * 100, 85.0), 2)
    integrity_state = "NOMINAL" if m_curr > 20 else "CRITICAL"
    
    table_data.append([time_val, mass_val, energy_val, activity_state, eff_val, integrity_state])

# Вывод >= 6 строк с >= 4 числовыми колонками
print(f"{headers[0]:<12} {headers[1]:<12} {headers[2]:<15} {headers[3]:<15} {headers[4]:<12} {headers[5]:<15}")
print("-" * 80)
for row in table_data:
    print(f"{row[0]:<12.2f} {row[1]:<12.4f} {row[2]:<15.2f} {row[3]:<15} {row[4]:<12.2f} {row[5]:<15}")

# Проверка закона сохранения
final_mass_loss = initial_mass - solution[-1, 0]
total_work_done = params[1] * t[-1] + solution[-1, 1]
max_possible_energy = (final_mass_loss / 55.84) * 2 * 96485 * 1.2
assert total_work_done <= max_possible_energy, "Energy conservation violated!"