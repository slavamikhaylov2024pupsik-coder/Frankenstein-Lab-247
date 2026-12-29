import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, s2p_map_efficiency, bio_degradation_rate):
    """
    Моделирование цикла 'Жесткость - Деградация'.
    state[0]: Концентрация твердой фазы (Rigid)
    state[1]: Концентрация ионов в растворе (Fluid)
    state[2]: Энергетический потенциал (Degradation Power)
    """
    rigid, fluid, energy = state
    
    # Скорость коррозии (A) питает энергетический потенциал
    degradation = bio_degradation_rate * rigid
    
    # Восстановление (non-A) через S2P-картирование (S2P map efficiency)
    regeneration = s2p_map_efficiency * energy * fluid
    
    dr_dt = -degradation + regeneration
    df_dt = degradation - regeneration
    de_dt = (degradation * 0.45) - (regeneration * 0.55) # Потери на термодинамику
    
    return [dr_dt, df_dt, de_dt]

# Параметры (основаны на D1 и D2)
s2p_map_efficiency = 0.82  # Эффективность извлечения структуры из потенциала
bio_rate = 0.15           # Скорость метаболизма Halomonas titanicae
initial_state = [100.0, 0.0, 10.0]
t = np.linspace(0, 100, 10)

solution = odeint(system_dynamics, initial_state, t, args=(s2p_map_efficiency, bio_rate))

print(f"{'Time (h)':<10} | {'Rigid Mass':<12} | {'Fluid Mass':<12} | {'Energy (J)':<12} | {'Stability (%)':<15}")
print("-" * 70)

for i in range(len(t)):
    stability = (solution[i, 0] / initial_state[0]) * 100
    print(f"{t[i]:<10.2f} | {solution[i, 0]:<12.4f} | {solution[i, 1]:<12.4f} | {solution[i, 2]:<12.4f} | {stability:<15.2f}")

# Проверка на параконсистентность: система должна стремиться к аттрактору, 
# где масса не равна 0, несмотря на постоянную деградацию.