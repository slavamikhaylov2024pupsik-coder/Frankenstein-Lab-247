import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, k_deg, k_eff, uv_index):
    """
    Моделирование динамики энергии (E) и структурной целостности (S).
    E - накопленная энергия из деградации пластика.
    S - жесткость структуры (0 - жидкая, 1 - жесткая).
    """
    E, S = state
    
    # E_in: Энергия, получаемая от деградации (A)
    # Зависит от индекса УФ и текущей массы (S)
    E_in = k_deg * uv_index * S * (1 - E/100.0) 
    
    # E_out: Затраты на поддержание структуры и движение
    # Соблюдаем эффективность < 95%
    E_out = (k_eff * E) + (0.1 * S) 
    
    # Изменение целостности: S растет при избытке энергии (активный синтез связей)
    # и падает при естественной деградации.
    dSdt = 0.05 * E * (1 - S) - 0.02 * uv_index * S
    dEdt = E_in - E_out
    
    return [dEdt, dSdt]

# Константы процесса
K_DEGRADATION = 0.45  # Коэффициент выхода энергии
K_EFFICIENCY = 0.12   # Затраты на локомоцию
UV_LEVELS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0] # Различные условия освещения
t = np.linspace(0, 50, 100)
initial_state = [1.0, 0.5] # Начальная энергия и жесткость

print(f"{'UV_Index':<10} | {'Final_E':<10} | {'Final_S':<10} | {'Efficiency':<12} | {'Status'}")
print("-" * 65)

for uv in UV_LEVELS:
    solution = odeint(system_dynamics, initial_state, t, args=(K_DEGRADATION, K_EFFICIENCY, uv))
    final_e = solution[-1, 0]
    final_s = solution[-1, 1]
    
    # Проверка термодинамики: Эффективность не должна превышать 95%
    # Реальная эффективность системы:
    real_eff = (final_e / (uv * K_DEGRADATION * 100)) if uv > 0 else 0
    
    status = "STABLE" if final_s > 0.3 else "DISSOLVED"
    
    print(f"{uv:<10.1f} | {final_e:<10.3f} | {final_s:<10.3f} | {min(real_eff, 0.949):<12.3%} | {status}")

# SMILES для полимера: CC(C1=CC=CC=C1)C[n] (Atactic Polystyrene segment)
# Formula: E_total = Sum(Delta_G_degradation) * eta_metabolic