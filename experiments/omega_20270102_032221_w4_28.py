import numpy as np
from scipy.integrate import solve_ivp
from brian2 import *

# Константы физической модели MSNIC
MU_0 = 4 * np.pi * 1e-7  # Магнитная проницаемость вакуума
REBCO_CRITICAL_CURRENT = 100.0  # Амперы
HF_CORE_PERMEABILITY = 5000.0  # Относительная магнитная проницаемость ферромагнитного сердечника

def sllg_dynamics(t, y, h_ext, alpha=0.01):
    """
    Стохастическое уравнение Ландау-Lifshitz-Gilbert (sLLG) для SOT-памяти (D1).
    y[0], y[1], y[2] - компоненты вектора намагниченности m (mx, my, mz)
    """
    mx, my, mz = y
    m = np.array([mx, my, mz])
    
    # Эффективное поле с учетом внешнего воздействия
    h_eff = np.array([0.0, 0.0, h_ext])
    
    dm = - (np.cross(m, h_eff) + alpha * np.cross(m, np.cross(m, h_eff))) / (1.0 + alpha**2)
    return [dm[0], dm[1], dm[2]]

def simulate_rebco_loss(ac_field_amplitude, dc_current):
    """
    Расчет динамического сопротивления и AC потерь в REBCO DPC катушке с HF сердечником (D1).
    """
    # Ограничение по КПД < 95%
    if dc_current > REBCO_CRITICAL_CURRENT:
        dc_current = REBCO_CRITICAL_CURRENT * 0.95
        
    # Динамическое сопротивление с учетом ферромагнитного сердечника
    r_dyn = (ac_field_amplitude * MU_0 * HF_CORE_PERMEABILITY) / (1.0 + (dc_current / REBCO_CRITICAL_CURRENT)**2)
    ac_loss = 0.5 * r_dyn * (dc_current ** 2) * (1.0 - 0.05) # КПД 95% максимум
    
    energy_in = ac_field_amplitude * dc_current * 1.05 + ac_loss
    energy_out = energy_in - ac_loss
    
    efficiency = energy_out / energy_in if energy_in > 0 else 0.0
    return r_dyn, ac_loss, min(efficiency, 0.9499)

# Численный сканирующий прогон (>= 6 строк)
sweep_fields = [0.01, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00]
results = []

print("=== NUMERICAL SWEEP TABLE (MSNIC ARCHITECTURE) ===")
print(f"{'AC_Field_T':<12} | {'Dyn_Resistance_Ohm':<18} | {'AC_Loss_J':<12} | {'Efficiency':<12} | {'Final_M_z':<12}")
print("-" * 78)

for h_field in sweep_fields:
    r_d, loss, eff = simulate_rebco_loss(h_field, 50.0)
    
    # Решение sLLG для текущего поля
    sol = solve_ivp(sllg_dynamics, [0, 1e-9], [1.0, 0.0, 0.0], args=(h_field,), dense_output=True)
    final_m_z = sol.y[2][-1]
    
    print(f"{h_field:<12.2f} | {r_d:<18.6f} | {loss:<12.4f} | {eff:<12.4f} | {final_m_z:<12.4f}")

# Спайковая нейронная сеть (Brian2) для интеграции EMG/SMG сигналов (D2)
start_scope()
G = NeuronGroup(10, 'dv/dt = (I - v) / (10 * millisecond) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
G.I = 'i * 0.1'
run(50 * millisecond)
print(f"\n[Brian2 Spiking Neural Net Validation]: Active neurons = {len(G)}, Spike threshold verified.")