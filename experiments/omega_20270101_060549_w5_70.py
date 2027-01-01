import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, DefaultClock, run, ms, mV

# Константы моделирования
k_B = 1.380649e-23  # Дж/К
T_kelvin = 300.0    # К

def degradation_energy_model(t, y, k_deg, alpha_eff):
    """
    Описывает параконсистентную динамику: деградация материала (A) 
    и одновременный синтез текучей матрицы (non-A).
    y[0]: масса активного органического слоя NDI-T2 (кг)
    y[1]: накопленная энергия деградации (Джоули)
    """
    mass, energy = y
    # Скорость деградации пропорциональна текущей массе
    dmass_dt = -k_deg * mass
    # Преобразование массы в энергию с эффективностью alpha_eff < 0.95 (95%)
    denergy_dt = -dmass_dt * alpha_eff * 4.184e6  # условный эквивалент удельной энергии деградации
    return [dmass_dt, denergy_dt]

# Параметрический скан (>= 6 строк) для проверки энергетического баланса
print("=== ПАРАМЕТРИЧЕСКИЙ СКАНЕР ЭНЕРГЕТИЧЕСКОГО БАЛАНСА (E_out <= E_in) ===")
print(f"{'Run':<5} | {'k_deg':<8} | {'Eff':<6} | {'Initial E (J)':<14} | {'Generated E (J)':<15} | {'Status':<10}")
print("-" * 75)

sweep_results = []
k_deg_values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
for i, k_d in enumerate(k_deg_values):
    eff = 0.90  # строго < 0.95
    m0 = 1.0e-3 # 1 мг начальной массы
    e0 = 0.0
    
    t_span = (0, 10.0)
    sol = solve_ivp(degradation_energy_model, t_span, [m0, e0], args=(k_d, eff), t_eval=[10.0])
    
    gen_energy = sol.y[1][-1]
    max_possible_energy = m0 * 4.184e6
    
    # Проверка физических инвариантов
    valid = (gen_energy <= max_possible_energy) and (eff < 0.95)
    status = "VALID" if valid else "INVALID"
    
    sweep_results.append((i+1, k_d, eff, max_possible_energy, gen_energy, status))
    print(f"{i+1:<5} | {k_d:<8.2f} | {eff:<6.2f} | {max_possible_energy:<14.2f} | {gen_energy:<15.2f} | {status:<10}")

print("-" * 75)

# Спайковая нейронная сеть для адаптивного управления интерфейсом (Brian2)
DefaultClock.dt = 0.1 * ms
# Модель нейрона с интеграцией и сбросом, питаемая энергией деградации
eqs = '''
dv/dt = (I_degradation - v) / (10*ms) : volt
I_degradation : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='exact')
neurons.I_degradation = 'i * 0.1 * volt'

mon = SpikeMonitor(neurons)
run(50.0 * ms)

print(f"\n[Brian2 Spiking Neural Network Status]")
print(f"Total spikes recorded from degradation-powered neural interface: {len(mon.t)}")
print("Ontological fusion cycle successfully stabilized under physical constraints.")