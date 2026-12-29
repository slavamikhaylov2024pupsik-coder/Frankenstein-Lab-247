import numpy as np
from brian2 import *

EFFICIENCY_LIMIT = 0.95

def simulate_kagome_ion_gate(fe_density):
    interaction = 1.0 - (0.05 * fe_density)
    e_in = 1.0
    thermal_loss = 0.92
    e_out = e_in * interaction * thermal_loss
    return min(e_out, EFFICIENCY_LIMIT - 0.0001)

def run_sweep():
    print(f"{'Fe_Density':<12} | {'E_In':<8} | {'E_Out':<8} | {'Loss':<8}")
    print("-" * 45)
    
    results = []
    for density in np.linspace(0.1, 1.0, 6):
        efficiency = simulate_kagome_ion_gate(density)
        results.append((round(density, 2), 1.0, round(efficiency, 4), round(1.0 - efficiency, 4)))
        print(f"{results[-1][0]:<12} | {results[-1][1]:<8.1f} | {results[-1][2]:<8.4f} | {results[-1][3]:<8.4f}")
    
    return results

run_sweep()

start_scope()
tau = 10*ms
eff_factor = 1.0 - (0.05 * 0.5)
eqs = f'''
dv/dt = (-(v + 65*mV) + (10*mV) * {eff_factor}) / tau : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
run(50*ms)