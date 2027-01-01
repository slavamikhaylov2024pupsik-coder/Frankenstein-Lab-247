import numpy as np
import pandas as pd
from brian2 import *

# Константы системы
eff_max = 0.95
input_energy_base = 100.0

def calculate_cycle(stress_level):
    """
    Моделирование цикла: деградация дает жесткость.
    Energy conservation: E_out = E_in * efficiency * (1 - entropy_factor)
    """
    entropy_factor = min(stress_level / 100.0, 0.4)
    efficiency = 0.92 - (entropy_factor * 0.1)
    e_out = input_energy_base * efficiency * (1.0 - entropy_factor)
    rigidity = 1.0 / (1.0 + np.exp(-(stress_level - 50) / 10))
    return round(e_out, 3), round(rigidity, 3)

# Sweep table
data = []
for stress in np.linspace(0, 100, 6):
    e_out, rig = calculate_cycle(stress)
    data.append([stress, e_out, rig])

df = pd.DataFrame(data, columns=["Stress_Level", "Energy_Out", "Rigidity_Index"])
print(df.to_string(index=False))

# Нейронная архитектура (Spiking Neural Network)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
group.I = [15*mV, 5*mV]
mon = SpikeMonitor(group)
run(50*ms)

print(f"\nSpike count: {mon.num_spikes}")