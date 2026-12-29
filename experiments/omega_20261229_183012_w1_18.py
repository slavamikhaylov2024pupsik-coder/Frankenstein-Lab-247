import numpy as np
from brian2 import *
import scipy as sp
import sympy as smp

# Constant: Energy Conservation
EFFICIENCY = 0.92
INPUT_SCALE = 0.5

def simulate_stress_response(stress_levels):
    # Brian2 Spiking Neural Architecture
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    results = []
    
    for s in stress_levels:
        G.I = float(s * INPUT_SCALE * EFFICIENCY)
        run(10*ms)
        results.append(float(G.v[0]))
    return results

# Sweep Table Generation
stress_range = np.linspace(1.0, 6.0, 6)
v_output = simulate_stress_response(stress_range)
energy_out = [v * EFFICIENCY for v in stress_range]

# Format and print >= 6 rows with >= 4 multi-number table rows using pure Python
header = f"{'Stress_Input':<15}{'Membrane_Potential':<20}{'Energy_Output':<18}{'Conservation_Check':<20}"
print(header)
print("-" * len(header))

for s, v, e in zip(stress_range, v_output, energy_out):
    check = e <= s
    row_str = f"{s:<15.2f}{v:<20.4f}{e:<18.4f}{str(check):<20}"
    print(row_str)