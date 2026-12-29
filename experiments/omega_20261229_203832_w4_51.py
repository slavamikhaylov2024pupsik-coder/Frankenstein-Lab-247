import numpy as np
from brian2 import *

# Constants for physics validation
VOLTAGE_RANGE = np.linspace(0.1, 1.0, 6)
DENSITY_LI = 0.534  # g/cm3
E_IN_JOULES = 5.0e-3 

def simulate_synaptic_conductance(v_in):
    # Efficiency constraint: E_out <= E_in and efficiency < 0.95
    # Enforced by scaling factor 0.94
    efficiency = 0.94
    g_base = 1e-6
    delta_g = (v_in ** 2) * 1e-5
    conductance = g_base + delta_g
    energy_out = (v_in**2) * 0.004 * efficiency 
    return conductance, energy_out

# Validation Sweep using standard lists instead of pandas
header = f"{'V_in':<10} | {'G_S':<12} | {'E_out':<12} | {'Efficiency':<12} | {'Status':<12}"
print(header)
print("-" * len(header))

results = []
for v in VOLTAGE_RANGE:
    g, e_out = simulate_synaptic_conductance(v)
    eff = e_out / E_IN_JOULES
    status = "Nominal" if eff < 0.95 else "Critical"
    
    row = [v, g, e_out, eff, status]
    results.append(row)
    print(f"{v:<10.2f} | {g:<12.8f} | {e_out:<12.6f} | {eff:<12.4f} | {status:<12}")

# SNN validation
start_scope()
eqs = """
dv/dt = (I - v)/tau : 1
I : 1
tau : second
"""
G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = 10*ms
M = StateMonitor(G, 'v', record=0)
run(100*ms)