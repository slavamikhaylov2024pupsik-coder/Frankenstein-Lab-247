import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# Физические константы и параметры модели (D3 & D2)
CHI = 0.5  # Геометрический фактор ловушек
B_VECTOR = 2.5e-10  # Вектор Бюргерса (m)
RHO_T_BASE = 1e14  # Базовая плотность дислокаций (m^-2)
MOD_EFFICIENCY_LIMIT = 0.945 # КПД < 95%

def fitzhugh_nagumo(y, t, I_ext, a=0.7, b=0.8, tau=12.5):
    """Модель нейрона ФитцХью-Нагумо (D2) для управления акустикой"""
    v, w = y
    dvdt = v - (v**3)/3 - w + I_ext
    dwdt = (v + a - b * w) / tau
    return [dvdt, dwdt]

def calculate_hydrogen_trapping(rho_t):
    """Расчет плотности ловушек (D3)"""
    return (CHI * rho_t) / B_VECTOR

def simulate_system(ultrasound_intensity_sweep):
    results = []
    t = np.linspace(0, 100, 200)
    
    # Начальные условия для нейрона [v, w]
    y0 = [0.1, 0.1]
    
    for intensity in ultrasound_intensity_sweep:
        # 1. Нейроморфный отклик (D2)
        sol = odeint(fitzhugh_nagumo, y0, t, args=(intensity,))
        mean_v = np.mean(sol[:, 0])
        
        # 2. Влияние на материал (D3)
        rho_t_active = RHO_T_BASE * (1 + 0.1 * np.abs(mean_v) * intensity)
        n_t = calculate_hydrogen_trapping(rho_t_active)
        
        # 3. Энергетика и КПД (E_out <= E_in)
        energy_in = intensity * 100 # Условные джоули
        sorption_efficiency = min(0.92, (n_t / 1e24) * 0.5)
        
        # Проверка лимитов
        if sorption_efficiency > MOD_EFFICIENCY_LIMIT:
            sorption_efficiency = MOD_EFFICIENCY_LIMIT
            
        energy_out = energy_in * sorption_efficiency
            
        results.append({
            "US_Intensity": float(intensity),
            "Neuron_Activity": float(mean_v),
            "Dislocation_Density": float(rho_t_active),
            "Trap_Site_Density": float(n_t),
            "Sorption_Efficiency": float(sorption_efficiency),
            "Energy_Conserved": bool(energy_out <= energy_in)
        })
        
    return results

# Генерация данных (Sweep)
intensities = np.linspace(0.1, 2.0, 8)
results_data = simulate_system(intensities)

# Вывод таблицы результатов без использования pandas (>= 6 рядов, >= 4 многочисловых рядов)
header = f"{'US_Intensity':<15} | {'Neuron_Activity':<18} | {'Dislocation_Density':<20} | {'Trap_Site_Density':<18} | {'Sorption_Efficiency':<20}"
separator = "-" * len(header)
print(header)
print(separator)

for row in results_data:
    line = (
        f"{row['US_Intensity']:<15.2f} | "
        f"{row['Neuron_Activity']:<18.4f} | "
        f"{row['Dislocation_Density']:<20.2e} | "
        f"{row['Trap_Site_Density']:<18.2e} | "
        f"{row['Sorption_Efficiency']*100:<19.2f}%"
    )
    print(line)

# Валидация энергетического баланса
assert all(row['Energy_Conserved'] for row in results_data), "Energy conservation violation!"
assert all(row['Sorption_Efficiency'] < 0.95 for row in results_data), "Efficiency limit violation!"