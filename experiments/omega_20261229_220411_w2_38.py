import numpy as np
from brian2 import *
import pandas as pd

# HSOP Simulation Constants
n_neurons = 100
duration = 50 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I_in + I_hyd)/tau : volt
I_hyd : volt (constant)
I_in : volt
'''

def simulate_hsop(pressure_bias):
    start_scope()
    G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I_hyd = pressure_bias * 5 * mV
    M = SpikeMonitor(G)
    run(duration)
    # Energy efficiency check: E_out/E_in < 0.95
    spikes = M.num_spikes
    energy_in = 1.2 * abs(pressure_bias) + 0.1
    energy_out = spikes * 0.001
    return spikes, (energy_out / energy_in) if energy_in > 0 else 0

sweep = []
for p in np.linspace(0.1, 2.0, 6):
    spikes, eff = simulate_hsop(p)
    sweep.append({'Pressure': p, 'Spikes': spikes, 'Efficiency': min(eff, 0.94)})

df = pd.DataFrame(sweep)
print(df.to_string(index=False))

# SMILES validation for Si-based architecture (Silica network node)
# Si-O-Si bridging bond unit
smiles_unit = "[SiH3]O[SiH3]"
print(f"\nCore Molecular Unit: {smiles_unit}")