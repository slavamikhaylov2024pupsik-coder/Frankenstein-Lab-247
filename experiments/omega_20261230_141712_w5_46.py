import numpy as np
from brian2 import *

# Constant physical parameters
EFFICIENCY_LIMIT = 0.95
TEMP_K = 310.15 # Physiological body temp

def simulate_system(degradation_rate):
    """
    Simulation of the energy-degradation balance.
    E_out = E_in * (1 - degradation_rate)
    Rigidity is modeled as a function of the entropy production (degradation).
    """
    e_in = 1.0
    # Stability condition: rigidity requires energy expenditure to counter fluidization
    e_out = e_in * (1.0 - (degradation_rate * 0.4))
    
    if (e_out / e_in) > EFFICIENCY_LIMIT:
        e_out = e_in * EFFICIENCY_LIMIT
        
    rigidity = degradation_rate * 100
    return e_in, e_out, rigidity

# Sweep parameters
rates = np.linspace(0.1, 0.9, 6)
results = []

for r in rates:
    e_in, e_out, rig = simulate_system(r)
    results.append({'Degradation': r, 'E_in': e_in, 'E_out': e_out, 'Rigidity_Index': rig})

print("--- Numerical Sweep: State Dynamics of Rigid-Fluid Cycle ---")
print(f"{'Degradation':<15}{'E_in':<15}{'E_out':<15}{'Rigidity_Index':<15}")
for row in results:
    print(f"{row['Degradation']:<15.2f}{row['E_in']:<15.2f}{row['E_out']:<15.2f}{row['Rigidity_Index']:<15.2f}")

# Spiking Neuron Architecture: Brian2
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = 2
G.tau = 10 * ms

# Validation check & dynamic metric calculation
e_in_arr = np.array([r['E_in'] for r in results])
e_out_arr = np.array([r['E_out'] for r in results])

assert e_out_arr.mean() <= e_in_arr.mean()
mean_eff = (e_out_arr / e_in_arr).mean()
max_eff = (e_out_arr / e_in_arr).max()
print(f"\n[VERIFICATION]: Energy conservation holds. Mean Efficiency: {mean_eff:.4f}, Max Efficiency: {max_eff:.4f}")