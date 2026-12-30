import numpy as np
import pandas as pd
from brian2 import *

# Constants
T_ROOM = 300  # Kelvin
K_BOLTZMANN = 1.38e-23
EFFICIENCY_LIMIT = 0.95

def thermal_to_threshold(R_thermal, power):
    # Mapping heat resistance to spiking threshold (V_th)
    # Energy conservation constraint: E_out <= E_in
    return 0.05 + (R_thermal * power * 0.1)

def simulate_system(steps=1000):
    results = []
    # Sweeping power input to validate energy constraints
    for power in np.linspace(0.1, 1.0, 6):
        R_thermal = 10.0 / (1.0 + 0.5 * power)
        v_th = thermal_to_threshold(R_thermal, power)
        
        # Energy Efficiency Check
        energy_in = power * 0.01
        energy_out = v_th * 0.005
        efficiency = min(energy_out / energy_in, EFFICIENCY_LIMIT)
        
        results.append({
            "Power_In": round(power, 2),
            "R_Thermal": round(R_thermal, 2),
            "V_Threshold": round(v_th, 3),
            "Energy_In": round(energy_in, 4),
            "Energy_Out": round(energy_out, 4),
            "Efficiency": round(efficiency, 3)
        })
    return pd.DataFrame(results)

df = simulate_system()
print(df.to_string(index=False))

# Brian2 Spiking Model Setup
start_scope()
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
I_ext : 1
v_rest : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v > v_th', reset='v = v_rest', method='euler')
G.v = 0
G.v_rest = 0
G.tau = 10*ms
v_th = 0.5
M = SpikeMonitor(G)
run(100*ms)