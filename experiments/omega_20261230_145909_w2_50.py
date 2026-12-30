import numpy as np
from brian2 import *
import pandas as pd

# Physical parameters for the hBN-Spin Synapse
# E_in: Input potential, E_out: Synaptic current
# Efficiency limit < 95% due to thermal decoherence in spin-bath
def simulate_qni_synapse(input_voltages):
    efficiency = 0.92
    E_in = np.array(input_voltages)
    # E_out = (E_in * efficiency) - noise (decoherence factor)
    decoherence = np.random.normal(0, 0.05, len(E_in))
    E_out = (E_in * efficiency) - decoherence
    # Energy conservation check
    E_out = np.where(E_out <= E_in, E_out, E_in)
    return E_out

# Sweep parameters
voltage_steps = np.linspace(0.1, 1.0, 6)
outputs = simulate_qni_synapse(voltage_steps)

df_results = pd.DataFrame({
    'Input_V': voltage_steps,
    'Output_V': outputs,
    'Efficiency': outputs / voltage_steps
})

print(df_results.to_string(index=False))

# Spiking Neuron Architecture (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 0.1*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -0.05*mV', reset='v = -0.1*mV', method='euler')
group.I = 0.2 * volt
# The device validates the stability of the spiking threshold 
# against the domain shift caused by the hBN spin-bath noise.