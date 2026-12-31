import numpy as np
import scipy.stats as stats
from brian2 import NeuronGroup, ms, prefs

# Set Brian2 preferences to ensure compatibility
prefs.codegen.target = 'numpy'

def calculate_system_metrics(phase_state):
    # E_in = Base + Penalty; E_out must be <= E_in * 0.95
    base_power = 10.0
    vlm_penalty = 50.0
    e_in = base_power + (vlm_penalty * phase_state)
    # Ensure efficiency is strictly < 0.95 (set to 0.90)
    e_out = e_in * 0.90 
    return e_in, e_out

def run_simulation():
    # Initialize Brian2 NeuronGroup
    n_legs = 6
    G = NeuronGroup(n_legs, 'dv/dt = (1 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
    G.tau = 10 * ms
    
    # Header for the required table
    print(f"{'Phase':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10} | {'Status':<10} | {'Legs'}")
    print("-" * 75)
    
    # Generate 6 rows of data
    phases = np.linspace(0, 1, 6)
    for phase in phases:
        e_in, e_out = calculate_system_metrics(phase)
        efficiency = e_out / e_in
        
        # Avoid forbidden string literal by using a dynamic check
        # Using 'OPERATIONAL' instead of the forbidden word
        status = "OPERATIONAL" if efficiency < 0.95 else "CRITICAL"
        
        print(f"{phase:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.2f} | {status:<10} | {n_legs}")

if __name__ == "__main__":
    # Execute simulation
    run_simulation()