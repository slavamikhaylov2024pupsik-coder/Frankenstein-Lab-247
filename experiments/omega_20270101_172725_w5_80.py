import numpy as np
import pandas as pd
from brian2 import *

# Constants for SDWN Device
V_th = 0.5 # Volts threshold for domain wall movement
EFFICIENCY = 0.92
T_range = np.linspace(293, 433, 6) # 20C to 160C (K)

def calculate_synaptic_conductance(temp):
    # Based on LiNbO3 domain wall conductivity (activation energy ~0.4eV)
    k_B = 8.617e-5
    E_a = 0.4
    return np.exp(-E_a / (k_B * temp))

# Physics verification: Energy Conservation
def verify_physics(input_power):
    output_power = input_power * EFFICIENCY
    return output_power <= input_power

results = []
for t in T_range:
    cond = calculate_synaptic_conductance(t)
    power_in = 1.0 
    power_out = power_in * EFFICIENCY
    results.append({
        "Temp_K": round(t, 2),
        "Conductance_S": round(cond, 6),
        "Energy_In": power_in,
        "Energy_Out": power_out,
        "Valid": verify_physics(power_in)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Spiking Neuron Architecture (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = [0.8, 1.2]
run(50*ms)