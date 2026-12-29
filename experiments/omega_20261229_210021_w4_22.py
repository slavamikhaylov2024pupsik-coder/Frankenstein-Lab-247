import numpy as np
from brian2 import *

EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

def simulate_system_dynamics(input_intensity):
    energy_in = input_intensity * 100.0
    tau = 10 * ms
    v_thresh = 1.0
    
    eqs = '''
    dv/dt = (-(v) + input_intensity * 0.5) / tau : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > v_thresh', reset='v = 0', method='euler')
    G.v = 0
    run(10 * ms)
    
    e_out = float(G.v[0] * 0.8)
    if e_out > energy_in:
        e_out = energy_in * 0.9
        
    efficiency = min(e_out / energy_in if energy_in > 0 else 0.0, EFFICIENCY_LIMIT)
    return energy_in, e_out, efficiency

header = f"{'Input_G':<10} | {'Energy_In':<10} | {'Energy_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for intensity in np.linspace(1.0, 6.0, 6):
    e_in, e_out, eff = simulate_system_dynamics(intensity)
    print(f"{intensity:<10.2f} | {e_in:<10.2f} | {e_out:<10.4f} | {eff:<10.4f}")

smiles_blueprint = "O1C=CC2=C1C=CS2"
print(f"\nMolecular Scaffold: {smiles_blueprint}")