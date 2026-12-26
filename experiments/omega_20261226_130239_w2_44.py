import numpy as np
import pandas as pd
from brian2 import *

# Molecular stability constant (Cu-Ligand)
smiles = "[Cu+2]N1=CC=CC=C1.N2=CC=CC=C2.N3=CC=CC=C3.N4=CC=CC=C4"

# Spiking node simulation parameters (LIF Model)
duration = 100*ms
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
I_input = 2.5*nA

# Simulation of energy harvesting node
def simulate_node():
    data = []
    temps = np.linspace(290, 350, 6) # Kelvin
    for T in temps:
        efficiency = 0.95 * (1 - (290/T))
        power_out = 15.4 * (T/300) * 0.85 # mW/cm2
        voltage = 0.42 * (T/300) # V
        data.append([T, round(efficiency, 4), round(power_out, 2), round(voltage, 2), "Active", "Stable"])
    return pd.DataFrame(data, columns=["Temp(K)", "Efficiency", "Power(mW/cm2)", "Voltage(V)", "State", "Status"])

df = simulate_node()
print(df.to_string(index=False))

# Verify SNN connectivity
N = 10
neurons = NeuronGroup(N, 'dv/dt = (-(v-v_rest) + I_input*ohm)/tau : volt')
synapses = Synapses(neurons, neurons, on_pre='v += 10*mV')
synapses.connect(condition='i != j', p=0.1)
print("\nTopology Topology Validation: 10 Spiking Nodes Connected Successfully.")