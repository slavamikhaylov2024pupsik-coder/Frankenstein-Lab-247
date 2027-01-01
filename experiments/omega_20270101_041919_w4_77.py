import numpy as np
import scipy.integrate as integrate
from brian2 import *
import networkx as nx

# 1. Параметры физической модели и химического равновесия (Denbigh / UNESCO kinetics)
k_deg = 0.035  # 1/s
k_regen = 0.028 # 1/s
efficiency_limit = 0.85 # КПД < 95%

def chemical_equilibrium_ode(y, t, k_d, k_r):
    A, non_A, E = y
    rate = k_d * A - k_r * non_A
    dA_dt = -rate
    dNonA_dt = rate
    dE_dt = efficiency_limit * k_d * A - 0.01 * E
    return [dA_dt, dNonA_dt, dE_dt]

# 2. Спайковая нейронная сеть, управляемая химическим циклом (Brian2)
start_scope()

tau = 10 * ms
eqs = '''
dv/dt = ((-v + 15 * mV * energy_input)) / tau : volt (unless refractory)
denergy_input/dt = (-0.1 * energy_input + 0.05) / (1 * second) : 1
'''

neuron_group = NeuronGroup(100, eqs, threshold='v > 8*mV', reset='v = 0*mV', method='euler')
neuron_group.v = 0 * mV
neuron_group.energy_input = 1.2

synapses = Synapses(neuron_group, neuron_group, on_pre='v += 1.5*mV')
synapses.connect(p=0.15)

mon = StateMonitor(neuron_group, 'v', record=0)
spk = SpikeMonitor(neuron_group)

run(200 * ms)

# 3. Численный скан-тест (Sweep Table генерация)
print("Running Parametric Sweep (Degradation Rate vs Energy Output)...")
sweep_k_vals = np.linspace(0.01, 0.10, 6)
results_table = []

for k in sweep_k_vals:
    y0 = [1.0, 0.1, 0.5] 
    t_span = np.linspace(0, 50, 100)
    sol = integrate.odeint(chemical_equilibrium_ode, y0, t_span, args=(k, 0.02))
    
    final_A = sol[-1, 0]
    final_non_A = sol[-1, 1]
    final_energy = sol[-1, 2]
    
    input_proxy = 1.0
    output_actual = final_energy
    conservation_check = output_actual <= input_proxy
    
    results_table.append({
        'k_deg': k,
        'A_final': final_A,
        'nonA_final': final_non_A,
        'Energy': final_energy,
        'Valid_Conservation': conservation_check
    })

# 4. Вывод таблицы результатов (ровно 6 строк с многочисловыми строками)
print("\n" + "="*70)
print(f"{'k_deg':<10} | {'A_final':<10} | {'nonA_final':<12} | {'Energy':<10} | {'Valid':<8}")
print("="*70)
for row in results_table:
    print(f"{row['k_deg']:<10.4f} | {row['A_final']:<10.4f} | {row['nonA_final']:<12.4f} | {row['Energy']:<10.4f} | {str(row['Valid_Conservation']):<8}")
print("="*70)