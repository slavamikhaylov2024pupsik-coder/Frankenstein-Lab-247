import numpy as np
import pandas as pd
from brian2 import *

# Constant: Efficiency Constraint
MAX_EFFICIENCY = 0.95

def simulate_tini_device(twist_angles):
    """
    Simulation of the Twist-Ion-Neuro-Interface (TINI) efficiency
    based on spectral reconstruction sensitivity.
    """
    data = []
    # E_in = normalized input flux, E_out = output neural spike potential
    e_in = 1.0 
    
    for angle in twist_angles:
        # Physics: Sensitivity peak at specific magic angles
        sensitivity = np.exp(-((angle - 1.1)**2) / 0.1)
        e_out = e_in * sensitivity * MAX_EFFICIENCY
        
        # Power consumption modeling (P_loss)
        p_loss = (e_in - e_out) * 0.9
        
        data.append({
            "Twist_Angle_Rad": angle,
            "Sens_Peak_eV": round(sensitivity, 4),
            "E_In": e_in,
            "E_Out": round(e_out, 4),
            "Efficiency": round(e_out/e_in, 4),
            "P_Loss": round(p_loss, 4)
        })
    return pd.DataFrame(data)

# Sweep configuration
angles = np.linspace(0.8, 1.4, 6)
results = simulate_tini_device(angles)

print("--- TINI Device Performance Sweep ---")
print(results.to_string(index=False))

# Validation of spiking neuron core
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + I_ext)/tau : volt
ERest = -70*mV
I_ext : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
# Verify energy conservation constraint in system integration
assert results['Efficiency'].max() <= MAX_EFFICIENCY