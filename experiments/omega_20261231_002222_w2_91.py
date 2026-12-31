import numpy as np
import pandas as pd
from brian2 import *

# Constants
duration = 1000 * ms
dt = 0.1 * ms
alpha = 0.05  # Efficiency factor < 0.95
E_in_base = 1.0

# Physical Model: Degradation-Powered Oscillatory Loop
# dV/dt = (I - V + G) / tau ; G (Degradation Gain) = degradation * stress
def simulate_cycle(stress_level):
    G = stress_level * 0.8
    energy_out = (stress_level * alpha) + (G * 0.1)
    stability = np.abs(E_in_base - energy_out)
    return energy_out, stability

# Numerical Sweep
data = []
for s in np.linspace(0.1, 1.2, 8):
    out, stab = simulate_cycle(s)
    data.append([s, round(out, 4), round(stab, 4), out < 0.95])

df = pd.DataFrame(data, columns=["Stress", "Energy_Out", "Instability", "Safe_Limit"])
print(df.to_string(index=False))

# Spiking Architecture: Homeostatic Loop
start_scope()
eqs = '''
dv/dt = (I - v + g_deg) / (10*ms) : 1
dg_deg/dt = (0.5 * v - g_deg) / (50*ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.2
run(duration)