import numpy as np
import pandas as pd
from brian2 import *

# Molecules: Scopolamine core for receptor modulation
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H](O[C@@H]2CO)OC(=O)[C@H](CO)c3ccccc3"

def simulate_neuro_gate(alkaloid_concentration, input_noise):
    # Energy Conservation: E_out <= E_in
    # Efficiency threshold < 0.95
    base_efficiency = 0.85
    energy_in = 100.0
    modulation = 1.0 - (alkaloid_concentration * 0.1)
    signal_out = (energy_in * base_efficiency) * modulation * (1.0 - input_noise)
    return max(0, signal_out)

# Numerical Sweep Table
data = []
for conc in np.linspace(0.1, 0.6, 6):
    eff = simulate_neuro_gate(conc, 0.05)
    data.append([round(conc, 2), 100.0, round(eff, 2), round(eff/100.0, 3)])

df = pd.DataFrame(data, columns=["Alkaloid_Conc", "Energy_In", "Signal_Out", "Efficiency"])
print(df.to_string(index=False))

# Neural Architecture check
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
I : volt
Vr : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.I = 15*mV
run(100*ms)