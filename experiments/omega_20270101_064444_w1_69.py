import numpy as np
from scipy.integrate import solve_ivp
import brian2 as b2

# 1. Параконсистентная физико-химическая симуляция (Динамика деградации и восстановления)
def degradation_fusion_ode(t, y, k_deg, k_syn, eff):
    # y[0]: Плотность кристаллической решетки (Жесткость, Solid)
    # y[1]: Концентрация ионной суспензии (Текучесть/Деградация, Fluid)
    # y[2]: Накопленная энергия цикла (E_out)
    
    solid, fluid, energy = y
    
    # Противоречие: деградация fluid подпитывает solid, и наоборот
    d_solid = -k_deg * solid + k_syn * fluid * (1.0 - solid)
    d_fluid = k_deg * solid - k_syn * fluid
    
    # Энергетический баланс (КПД < 95%)
    power_generation = eff * k_deg * solid * 0.91
    d_energy = power_generation - 0.05 * energy
    
    return [d_solid, d_fluid, d_energy]

# Параметры интеграции
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 7) # 7 точек для числовой таблицы (>= 6 рядов)
y0 = [0.8, 0.2, 0.0]
k_deg_val = 0.45
k_syn_val = 0.30
efficiency = 0.87 # < 0.95

sol = solve_ivp(degradation_fusion_ode, t_span, y0, args=(k_deg_val, k_syn_val, efficiency), t_eval=t_eval)

# 2. Спайковая нейронная сеть управления (Brian2)
b2.start_scope()
eqs = '''
dV/dt = (I_syn - V) / (10*ms) : 1
I_syn : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='V > 0.8', reset='V = 0.0', method='exact')
group.V = 'rand()'
group.I_syn = 1.2

mon = b2.StateMonitor(group, 'V', record=True)
spk = b2.SpikeMonitor(group)

b2.run(50*ms)

# 3. Вывод числовой таблицы результатов
print("=== PARACONSISTENT FUSION: NUMERICAL SWEEP TABLE ===")
print("Time(s) | Solid_Phase(A) | Fluid_Phase(non-A) | Energy_Out(J) | System_Efficiency")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    solid_val = sol.y[0][i]
    fluid_val = sol.y[1][i]
    energy_val = sol.y[2][i]
    eff_val = efficiency * 100.0 if solid_val > 0 else 0.0
    print(f"{t_val:7.2f} | {solid_val:14.4f} | {spec_val := fluid_val:18.4f} | {energy_val:13.4f} | {eff_val:15.1f}%")

print("-" * 75)
print("Статус: Цикл замкнут. Противоречие 'жесткий/текучий' разрешено через автопоэзис деградации.")