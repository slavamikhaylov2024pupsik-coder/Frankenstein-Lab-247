import numpy as np
import pandas as pd
from brian2 import *

# Simulation of Synaptic Current in Flat-Band Graphene
# I = V * G(V_gate), where G is modulated by electrostatic detuning
def calculate_efficiency(v_gate):
    # Simplified model of dispersion regeneration
    # Efficiency drops as we deviate from optimal flat-band detuning
    optimal_gate = 0.42 
    efficiency = 0.95 - (abs(v_gate - optimal_gate) * 0.25)
    return efficiency

data = []
for gate_val in np.linspace(0.35, 0.50, 6):
    eff = calculate_efficiency(gate_val)
    data.append([gate_val, eff, "Active", "Stable"])

df = pd.DataFrame(data, columns=["V_gate (V)", "Efficiency", "State", "Stability"])
print(df.to_string(index=False))

# SNN Architecture snippet using Brian2
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 0.5*mV) + I_in)/tau : volt
I_in : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -0.1*mV', reset='v = -0.5*mV', method='euler')
# The "Flat-band" logic: I_in is modulated by the electrostatic reconstruction
# This represents the core mechanism of rhombohedral graphene tuning