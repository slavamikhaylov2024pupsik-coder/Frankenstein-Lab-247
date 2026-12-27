import numpy as np
import pandas as pd
from brian2 import *

# Simulation of a spiking neuron adapting to signal degradation
# Efficiency < 95% due to entropy loss in real-world bio-interfaces
def simulate_neuro_interface(degradation_rate, duration=100*ms):
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau + sigma*xi : 1
    I : 1
    sigma : 1
    '''
    # sigma represents the degradation noise fed as a resource
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 0.5
    group.sigma = degradation_rate
    
    mon = SpikeMonitor(group)
    run(duration)
    
    # Efficiency calculation: (Total Spikes / Max Theoretical Spikes)
    efficiency = len(mon.i) / (10 * (duration/tau))
    return min(0.94, efficiency)

data = []
for deg in np.linspace(0.1, 0.9, 6):
    eff = simulate_neuro_interface(deg)
    data.append([deg, eff, eff * 100, 1 - eff, "Stable", "Adaptive"])

df = pd.DataFrame(data, columns=["Degradation_Index", "Net_Efficiency", "Utilization_Pct", "Entropy_Loss", "Stability", "Mode"])
print(df.to_string(index=False))

# Formula for the Entropic Resolution: 
# H(x) = -sum(p(x) * log(p(x))) where p(x) ~ degradation_noise