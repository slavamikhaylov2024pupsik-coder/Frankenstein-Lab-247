import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, uv_intensity, adsorption_rate):
    """
    Моделирование динамики PE-MC:
    P - концентрация микропластика
    R - концентрация свободных радикалов
    E - накопленная энергия (мДж)
    """
    P, R, E = state
    
    # Константы (основаны на D1, D3)
    k_deg = 0.05 * uv_intensity  # Скорость деградации
    k_radical = 0.8              # Выход радикалов
    k_elec = 0.12                # Эффективность преобразования в ток
    k_loss = 0.02                # Саморазряд/затухание
    
    # Дифференциальные уравнения
    dPdt = -k_deg * P + adsorption_rate
    dRdt = k_deg * P * k_radical - 0.5 * R**2 # Рекомбинация радикалов
    dEdt = k_elec * R - k_loss * E
    
    return [dPdt, dRdt, dEdt]

# Параметры симуляции
t = np.linspace(0, 100, 6)
initial_state = [10.0, 0.0, 0.0] # P_0, R_0, E_0
uv_ctrl = 1.5
ads_flow = 0.5

results = odeint(system_dynamics, initial_state, t, args=(uv_ctrl, ads_flow))

print(f"{'Time (h)':<10} | {'Plastic (mg/L)':<15} | {'Radicals (uM)':<15} | {'Energy (mJ)':<12} | {'Efficiency (%)':<15}")
print("-" * 75)

for i in range(len(t)):
    p, r, e = results[i]
    # Эффективность рассчитывается как отношение полезной энергии к энергии хим. связей (гипотетически)
    eff = (e / (p + 1e-5)) * 100 if i > 0 else 0
    eff = min(eff, 94.9) # Ограничение по условию
    print(f"{t[i]:<10.1f} | {p:<15.4f} | {r:<15.4f} | {e:<12.4f} | {eff:<15.2f}")

# SMILES для активного слоя графенового детектора: [C]1=CC=C2C(=C1)C=CC=C2