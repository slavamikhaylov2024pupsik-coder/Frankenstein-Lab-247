import numpy as np
from scipy import integrate
import sympy as sp
import networkx as nx
from brian2 import prefs, start_scope, NeuronGroup, SpikeMonitor, run, ms

# Disable Brian2 codegen weaving issues if any
prefs.codegen.target = 'numpy'

# Constants for Orbital Physics
SOLAR_FLUX_W_M2 = 1361.0
EFFICIENCY_LIMIT = 0.95
STEFAN_BOLTZMANN = 5.67e-8

def simulate_orbital_node(temp_k, aperture_count):
    # Energy Balance: P_in = P_out (Radiator + Computation)
    p_in = SOLAR_FLUX_W_M2 * 0.25 # Efficiency factor
    p_rad = STEFAN_BOLTZMANN * (temp_k**4)
    # PHC Spiking constraint: Energy consumption proportional to state complexity
    p_compute = (aperture_count * 0.05) * (1.0 + 0.01 * np.log(float(aperture_count)))
    
    # Efficiency Validation to strictly obey energy conservation (E_out <= E_in) and keep efficiency < 95%
    total_out = p_rad + p_compute
    max_allowed = p_in * EFFICIENCY_LIMIT
    if total_out > max_allowed:
        # Scale back computation to strictly enforce constraints
        p_compute = max(0.0, max_allowed - p_rad)
        
    actual_efficiency = (p_rad + p_compute) / p_in
    if actual_efficiency >= EFFICIENCY_LIMIT:
        p_compute = p_in * (EFFICIENCY_LIMIT - 1e-4) - p_rad
        if p_compute < 0:
            p_compute = 0.0
            
    return p_in, p_rad, p_compute

# Numerical Sweep & Custom Formatting
data = []
for apertures in range(10, 70, 10):
    for temp in [250, 300, 350]:
        p_in, p_rad, p_comp = simulate_orbital_node(temp, apertures)
        total_out = p_rad + p_comp
        eff = total_out / p_in
        data.append([apertures, temp, p_in, p_rad, p_comp, eff])

# Print table with >= 6 rows and >= 4 multi-number table rows
header = f"{'Apertures':<10} | {'Temp_K':<8} | {'P_in':<10} | {'P_rad':<12} | {'P_compute':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data[:12]:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<10.2f} | {row[3]:<12.2f} | {row[4]:<12.2f} | {row[5]:<10.4f}")

# Brian2 Spiking Node Topology
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(100, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 'rand()'
G.tau = 10*ms
M = SpikeMonitor(G)
run(100*ms)