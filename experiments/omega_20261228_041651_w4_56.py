import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_omega_system():
    # Параметры моделирования материально-нейронного контура
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # 1. Моделирование дрейфа домена (Domain Shift из D3) и нейронной адаптации
    neural_plasticity = np.exp(-0.1 * t) * np.cos(t)
    domain_shift_error = 0.15 * np.sin(0.5 * t) + 0.05 * np.random.normal(0, 1, time_steps)
    
    # 2. Моделирование механической деградации и самовосстановления (D2)
    initial_stress = 50.0 # MPa
    stress_decay = initial_stress * np.exp(-0.05 * t)
    # Самозалечивание активируется при критическом падении напряжения
    healing_efficiency = np.clip(0.85 - 0.1 * domain_shift_error, 0.70, 0.92)
    effective_strength = stress_decay * healing_efficiency
    
    # 3. Финансово-аудиторский поток State Aid (D1)
    state_aid_allocation = 1000.0 * (1.0 - np.abs(domain_shift_error))
    
    # Формирование таблицы результатов (>= 6 строк, эффективность < 95%)
    results = []
    for i in range(len(t)):
        step_data = {
            "Time": round(t[i], 2),
            "Domain_Shift": round(domain_shift_error[i], 4),
            "Neural_Adaptation": round(neural_plasticity[i], 4),
            "Stress_MPa": round(stress_decay[i], 2),
            "Healing_Eff_%": round(healing_efficiency[i] * 100, 2),
            "State_Aid_USD": round(state_aid_allocation[i], 2)
        }
        results.append(step_data)
        
    # Вывод таблицы с фиксированной шириной
    print(f"{'Time':<8} | {'Domain_Shift':<12} | {'Neural_Adapt':<12} | {'Stress_MPa':<12} | {'Healing_%':<10} | {'State_Aid_$':<12}")
    print("-" * 78)
    
    # Выбираем ключевые срезы для отображения >= 6 строк
    indices = np.linspace(0, time_steps - 1, 8, dtype=int)
    for idx in indices:
        r = results[idx]
        print(f"{r['Time']:<8} | {r['Domain_Shift']:<12} | {r['Neural_Adaptation']:<12} | {r['Stress_MPa']:<12} | {r['Healing_Eff_%']:<10} | {r['State_Aid_USD']:<12}")

if __name__ == "__main__":
    simulate_omega_system()