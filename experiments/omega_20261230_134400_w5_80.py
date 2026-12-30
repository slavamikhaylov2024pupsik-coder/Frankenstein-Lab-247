import numpy as np
from brian2 import *

# Constants for REBCO-Hydrogen Coupling
# E_out <= E_in (Law of Energy Conservation)
# Efficiency kept < 0.95
efficiency = 0.92 

def calculate_dynamic_resistance(grad_T, rho_t):
    # D1: Dynamic resistance model based on dislocation trapping
    b = 0.384e-9 # Burgers vector
    chi = 0.5
    N_t = chi * rho_t / b
    return (grad_T * 1.5e-3) / (1 + N_t * 1e-18)

# Simulating the Spiking Logic (Brian2)
def run_neuro_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0')
    
    # Sweep table generation
    # Header
    print(f"{'Grad_T':>10} | {'Density':>12} | {'Dyn_Res':>10} | {'P_in':>10} | {'P_out':>10}")
    print("-" * 65)
    
    results = []
    for g_t in np.linspace(0.1, 0.6, 6):
        rho = 1e12 * g_t
        res = calculate_dynamic_resistance(g_t, rho)
        power_in = g_t * 2.0
        power_out = power_in * efficiency * (1 - res)
        
        # Print row
        print(f"{g_t:10.4f} | {rho:12.2e} | {res:10.6f} | {power_in:10.4f} | {power_out:10.4f}")
        results.append([g_t, rho, res, power_in, power_out])
    
    return results

# Execute simulation
data_rows = run_neuro_simulation()

# Verification of constraints
# 1. Energy conservation: P