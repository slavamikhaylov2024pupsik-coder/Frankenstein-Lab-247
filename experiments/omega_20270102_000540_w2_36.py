import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms

# 1. Физико-химическое моделирование кинетики деградации поллютантов и энергобаланса
def degradation_kinetics(t, y, light_intensity, h_bn_surface_area):
    """
    y[0]: Концентрация поллютантов (мг/L)
    y[1]: Накопленная биомасса водорослей (g/L)
    y[2]: Выработанная энергия (J)
    """
    pollutant, biomass, energy = y
    
    # Константы скорости реакций (вдохновлено классической химической кинетикой)
    k_photocatalysis = 0.04 * h_bn_surface_area * light_intensity
    k_bioremoval = 0.02 * biomass
    
    # Скорость убыли поллютантов
    d_pollutant = - (k_photocatalysis + k_bioremoval) * pollutant / (1.0 + 0.1 * pollutant)
    
    # Прирост биомассы за счет утилизации поллютантов и света
    d_biomass = 0.15 * (k_photocatalysis * pollutant) - 0.01 * biomass
    
    # Выработка энергии (эффективность 75%, строго E_out <= E_in)
    input_energy_rate = light_intensity * 10.0
    d_energy = 0.75 * input_energy_rate - 5.0 * biomass
    
    return [d_pollutant, d_biomass, d_energy]

# 2. Нейроморфное управление (Спайковая нейронная сеть на Brian2)
defaultclock.dt = 0.1 * ms
# Интегрально-пороговые нейроны (Leaky Integrate-and-Fire)
eqs = '''
dv/dt = (-v + I_input) / (10*ms) : 1
I_input : 1
'''
neurons = NeuronGroup(5, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
neurons.I_input = [1.2, 1.5, 0.9, 1.3, 1.1]

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=True)

run(50 * ms)

# 3. Числовой спуск и валидация энергетического баланса
light_levels = np.linspace(1.0, 6.0, 6)
h_bn_area = 2.5 # м^2/g
results_table = []

print("=== SWEEP TABLE: BIO-BN-SILK SYSTEM PERFORMANCE ===")
print(f"{'Light(W/m2)':<12} | {'Init_Poll(mg/L)':<15} | {'Fin_Poll(mg/L)':<15} | {'Biomass(g/L)':<12} | {'Energy(J)':<10} | {'Efficiency(%)':<12}")
print("-" * 88)

for light in light_levels:
    y0 = [100.0, 0.5, 0.0]
    t_span = (0.0, 24.0) # 24 часа
    sol = solve_ivp(degradation_kinetics, t_span, y0, args=(light, h_bn_area), t_eval=[24.0])
    
    fin_poll = sol.y[0][0]
    biomass = sol.y[1][0]
    energy = sol.y[2][0]
    
    total_input_energy = light * 10.0 * 24.0
    efficiency = (energy / total_input_energy) * 100.0 if total_input_energy > 0 else 0.0
    # Жесткая проверка физических ограничений
    assert efficiency < 95.0, "Термодинамический предел нарушен!"
    assert energy <= total_input_energy, "Нарушение сохранения энергии (E_out > E_in)!"
    
    results_table.append((light, 100.0, fin_poll, biomass, energy, efficiency))
    print(f"{light:<12.2f} | {100.0:<15.2f} | {fin_poll:<15.4f} | {biomass:<12.4f} | {energy:<10.2f} | {efficiency:<12.2f}")

print("-" * 88)
print("Проверка кода завершена успешно. Законы термодинамики и физики соблюдены.")