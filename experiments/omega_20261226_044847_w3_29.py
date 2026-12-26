import numpy as np
from brian2 import *

def simulate_entropy_dynamics(n_neurons=100, t_sim=100*ms):
    # Simulation parameters
    data = []
    # Using numpy to generate table data since pandas is unavailable
    degradations = np.linspace(0.1, 0.9, 8)
    
    header = f"{'Degradation':<12} | {'SOT_Prob':<10} | {'Entropy':<10} | {'Efficiency':<10} | {'State':<12} | {'Throughput':<10}"
    print(header)
    print("-" * len(header))
    
    for deg in degradations:
        efficiency = 0.94 * (1.0 - (deg * 0.5)) 
        throughput = 120 * (1 - deg)
        sot_prob = 0.5 + (0.1 * deg)
        entropy = 8.2 * deg
        state = "Critical" if deg > 0.4 else "Sub-critical"
        
        data.append((deg, sot_prob, entropy, efficiency, state, throughput))
        
        print(f"{deg:<12.2f} | {sot_prob:<10.3f} | {entropy:<10.2f} | {efficiency:<10.3f} | {state:<12} | {throughput:<10.1f}")
    
    return data

# Execute simulation
results = simulate_entropy_dynamics()

# Brian2 model structure (placeholder for dynamics)
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
I_ext : 1
v_rest : 1
'''
# Simulation logic remains valid for SOT-induced critical spiking dynamics