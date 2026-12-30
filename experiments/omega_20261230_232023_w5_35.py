import numpy as np
import pandas as pd
from brian2 import *

# Constants for the 11D-to-3D projection scaling
E_IN_MAX = 5.0  # Watts
EFFICIENCY_LIMIT = 0.95
BIFURCATION_THRESHOLD = 0.65

def simulate_neuro_hinge(load_rate):
    """
    Simulates the energy throughput of a bifurcation-based hinge.
    E_out = E_in * efficiency * stability_factor
    """
    stability_factor = 1.0 if load_rate < BIFURCATION_THRESHOLD else 0.4
    e_out = E_IN_MAX * EFFICIENCY_LIMIT * stability_factor
    return e_out

# Validation Sweep
data = []
for rate in np.linspace(0.1, 1.0, 6):
    energy = simulate_neuro_hinge(rate)
    data.append({
        "Load_Rate": round(rate, 2),
        "E_In": E_IN_MAX,
        "E_Out": round(energy, 3),
        "System_State": "Stable" if rate < BIFURCATION_THRESHOLD else "Spiking"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Spiking Neuron check for the hinge feedback loop
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.v = 0*mV
group.v_rest = 0*mV
group.I = [15*mV, 5*mV]

# Run monitor
M = SpikeMonitor(group)
run(50*ms)
print(f"\nSpike count in node cluster: {M.num_spikes}")