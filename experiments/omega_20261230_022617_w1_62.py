import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Параметры физической системы (энергетический баланс и термодинамика)
# Энергия входа (механическая/магнитная деградация) и выхода (ионный ток)
# Соблюдение ограничения: КПД < 95% (0.95), E_out <= E_in

def system_dynamics(t, y, mag_field):
    # y[0]: Структурная целостность решетки SnTe (0 = полностью разрушена/текучая, 1 = жесткая)
    # y[1]: Концентрация ионов/активность мембран Haloferax volcanii
    # y[2]: Накопленная энергия деградации
    integrity, ion_activity, energy_store = y
    
    # Скорость деградации пропорциональна магнитному полю и текучей фазе
    degradation_rate = mag_field * (1.0 - integrity) * 0.15
    # Скорость восстановления за счет ионного тока (электроосаждение)
    recovery_rate = ion_activity * integrity * 0.10
    
    d_integrity = recovery_rate - degradation_rate
    d_ion_activity = degradation_rate * 2.0 - ion_activity * 0.05
    
    # Энергетический приход от деградации
    energy_in = degradation_rate * 1.2
    # Энергетический расход (выход) с КПД 82% (< 95%)
    energy_out = energy_in * 0.82
    d_energy = energy_in - energy_out
    
    return [d_integrity, d_ion_activity, d_energy]

# 2. Численный прогон сканирования по параметрам магнитного поля (микросвип)
mag_fields = np.linspace(0.1, 2.1, 7)
results_table = []

print("=== NUMERICAL SWEEP TABLE (SnTe / Haloferax Volcanii Metamaterial) ===")
print(f"{'Mag_Field':<12} | {'Integrity':<10} | {'Ion_Activity':<14} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 75)

for B in mag_fields:
    sol = solve_ivp(system_dynamics, [0, 50], [0.9, 0.2, 0.0], args=(B,), t_eval=[50])
    final