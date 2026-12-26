import numpy as np
import pandas as pd
from brian2 import *

# Simulation of NV-center degradation vs annealing cycle
def simulate_stability():
    t_steps = 100
    neutron_fluence = np.linspace(1e12, 1e16, t_steps)
    # Efficiency function: (Degradation penalty) * (Annealing recovery)
    # Degradation modeled as log-loss, Annealing as local maxima optimization
    base_efficiency = 0.98
    degradation = 0.0005 * np.log10(neutron_fluence)
    annealing_recovery = 0.92 + 0.05 * np.sin(np.linspace(0, 10, t_steps))
    
    efficiency = base_efficiency - degradation + (1 - annealing_recovery) * 0.1
    
    data = {
        "Fluence_n_cm2": neutron_fluence,
        "Degradation_Rate": degradation,
        "Annealing_Cycles": np.round(annealing_recovery * 10),
        "System_Efficiency": np.clip(efficiency, 0.80, 0.94)
    }
    return pd.DataFrame(data)

df = simulate_stability()
print(df.iloc[::20].to_string(index=False))

# SNN representation of the control loop
prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.9, 0.8, 0.7, 0.6]
run(10*ms)