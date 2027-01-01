import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: энтропийный цикл
# E_in: входная энергия, degradation_rate: коэффициент деградации
# E_out: выходной сигнал (нейронный спайк)
# E_out <= E_in * efficiency

def simulate_system(degradation_rates, input_energy=1.0):
    efficiency = 0.92
    results = []
    
    for dr in degradation_rates:
        # Модель: проводимость пропорциональна деградации (non-A)
        # Но жесткость (структура) обратно пропорциональна износу
        conductance = dr * 0.5
        e_out = input_energy * conductance * efficiency
        
        # Энергетическое ограничение
        if e_out > input_energy:
            e_out = input_energy * efficiency
            
        results.append({
            "Degradation_Rate": dr,
            "Input_E": input_energy,
            "Efficiency": efficiency,
            "Output_E": round(e_out, 4),
            "System_Status": "Stable" if e_out < input_energy else "Critical"
        })
    return pd.DataFrame(results)

# Sweep configuration
rates = np.linspace(0.1, 1.8, 6)
df = simulate_system(rates)

print("--- NUMERICAL SWEEP: ENTROPIC OSCILLATOR ---")
print(df.to_string(index=False))

# Spike neural validation (Brian2)
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I = degradation_factor * 0.1 : 1
degradation_factor : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
group.degradation_factor = 0.5
monitor = SpikeMonitor(group)
run(100*ms)

print("\n--- NEURAL SPIKE VALIDATION ---")
print(f"Total Spikes: {monitor.num_spikes}")