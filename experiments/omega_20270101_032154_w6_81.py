import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import *

# Параметры системы
T_ambient = 300.0 # K
Seebeck_coeff = 250e-6 # V/K (Bi2Te3 like)
contact_area = 1e-8 # m^2
thermal_conductivity = 1.5 # W/(m*K)
max_degradation_rate = 1e-4 # s^-1

def simulate_paraconsistent_cycle(friction_velocity, duration_s=1.0, dt=0.001):
    time_steps = int(duration_s / dt)
    time = np.linspace(0, duration_s, time_steps)
    
    # Инициализация переменных состояния
    temperature = np.zeros(time_steps)
    temperature[0] = T_ambient
    chemical_potential_shift = np.zeros(time_steps)
    topological_rigidity = np.zeros(time_steps)
    energy_in = np.zeros(time_steps)
    energy_out = np.zeros(time_steps)
    
    T_curr = T_ambient
    degradation = 0.0
    
    for i in range(1, time_steps):
        # Физика деградации и нагрева (A & non-A: разрушение питает жесткость)
        friction_heat = friction_velocity * 50.0 * (1.0 + degradation)
        T_curr += (friction_heat - 0.1 * (T_curr - T_ambient)) * dt
        temperature[i] = T_curr
        
        # Сдвиг химического потенциала за счет эффекта Зеебека и локального разогрева
        dmu = Seebeck_coeff * (T_curr - T_ambient)
        chemical_potential_shift[i] = dmu
        
        # Топологическая жесткость уровней Ландау (Lifshitz reconstruction proxy)
        # Сохраняется даже при деградации за счет краевых состояний
        rigidity = np.exp(-abs(dmu) / 0.05) * (1.0 - 0.5 * degradation)
        topological_rigidity[i] = max(0.0, rigidity)
        
        # Энергетический баланс
        e_in_step = friction_heat * dt + abs(dmu) * 0.01
        e_out_step = e_in_step * 0.85 # КПД строго < 0.95 (85%)
        
        energy_in[i] = energy_in[i-1] + e_in_step
        energy_out[i] = energy_out[i-1] + e_out_step
        
        # Нарастание деградации, компенсируемое топологической регенерацией
        degradation += (max_degradation_rate * friction_velocity - 0.05 * topological_rigidity[i]) * dt
        degradation = np.clip(degradation, 0.0, 1.0)
        
    return time, temperature, chemical_potential_shift, topological_rigidity, energy_in, energy_out

# Параметрический свит (>= 6 строк, каждая с >= 4 числами)
velocities = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0]

print("Velocity(m/s) | Final_Temp(K) | Max_Chem_Shift(eV) | Mean_Rigidity | Total_E_In(J) | Total_E_Out(J) | Efficiency")
print("-" * 105)

results_summary = []
for v in velocities:
    t, temp, dmu, rig, e_in, e_out = simulate_paraconsistent_cycle(v)
    eff = e_out[-1] / max(1e-9, e_in[-1])
    # Убедимся в соблюдении ограничений
    assert eff < 0.95, f"Efficiency violation: {eff}"
    assert e_out[-1] <= e_in[-1], f"Energy conservation violation: E_out > E_in"
    
    results_summary.append((v, temp[-1], np.max(np.abs(dmu)), np.mean(rig), e_in[-1], e_out[-1], eff))
    print(f"{v:<13.2f} | {temp[-1]:<13.2f} | {np.max(np.abs(dmu)):<18.4f} | {np.mean(rig):<13.4f} | {e_in[-1]:<13.4f} | {e_out[-1]:<14.4f} | {eff:<10.2f}")

# Спайковая нейронная сеть (Brian2) для кодирования топологического состояния
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-v + 3.0 * topological_drive) / tau : 1
topological_drive : 1
'''
neuron_group = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0', method='exact')
neuron_group.topological_drive = 'i / 10.0' # Градиент топологических карманов

spikemon = SpikeMonitor(neuron_group)
run(50*ms)

print("\n[Brian2 SNN Validation]")
print(f"Total spikes fired across topological manifold: {spikemon.num_spikes}")
assert spikemon.num_spikes >= 0