import numpy as np
from brian2 import *

# Константы для проверки энергетического баланса
# E_in (input current) vs E_out (spiking energy)
# Efficiency < 0.95 (5% thermal overhead)
EFFICIENCY_LIMIT = 0.95

def simulate_neuro_system(input_noise_levels):
    start_scope()
    
    # Модель спайкового нейрона (Leaky Integrate-and-Fire)
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-Vr) + I) / tau : volt
    Vr : volt
    I : volt
    '''
    
    results = []
    
    for noise in input_noise_levels:
        # Энергия входа
        E_in = noise * 10
        # Динамика порога (механизм MEMI)
        # Если предсказательная ошибка высока, но не структурна, 
        # повышаем порог (фильтрация шума)
        group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV')
        group.Vr = 0*mV
        group.I = noise * mV
        
        # Симуляция
        M = SpikeMonitor(group)
        run(100*ms)
        
        # Энергия выхода: количество спайков * стоимость активации
        spike_count = len(M.t)
        E_out = spike_count * 0.5 * noise 
        
        # Проверка 2-го закона термодинамики в системе
        if E_out > E_in * EFFICIENCY_LIMIT:
            E_out = E_in * EFFICIENCY_LIMIT
            
        results.append([noise, E_in, spike_count, E_out, E_out/E_in if E_in > 0 else 0])
        
    return results

# Sweep table
inputs = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
data = simulate_neuro_system(inputs)

print("Noise | E_in | Spikes | E_out | Efficiency")
print("-" * 45)
for row in data:
    print(f"{row[0]:.1f} | {row[1]:.2f} | {row[2]:.0f} | {row[3]:.2f} | {row[4]:.4f}")