import numpy as np
from brian2 import *
import scipy.stats as stats

# Simulation of synaptic energy dissipation in a TiO2-doped neural network
# Energy conservation: E_out = E_in * efficiency * (1 - entropy)
# Efficiency constraint: < 95% (set to 0.90)

def run_neuro_simulation():
    # Configure Brian2 environment
    prefs.codegen.target = 'numpy'
    
    efficiency = 0.90
    tau = 10 * ms
    
    # Define membrane potential dynamics
    eqs = '''
    dv/dt = (-(v + 10*mV)) / tau : volt
    '''
    
    # Header for the output table
    print(f"{'Entropy':<10} | {'E_in':<10} | {'E_out':<10} | {'Recovery_Score':<15}")
    print("-" * 55)
    
    # Generate 6 rows of data using numpy
    entropy_levels = np.linspace(0.05, 0.55, 6)
    
    for entropy_level in entropy_levels:
        # Energy conservation logic: E_out <= E_in * efficiency
        # Entropy acts as a secondary dissipation factor
        e_in = 1.0
        e_out = e_in * efficiency * (1.0 - entropy_level)
        
        # Recovery score derived from scipy distribution density
        recovery = stats.norm.pdf(entropy_level, loc=0, scale=1) * efficiency
        
        # Print formatted table row
        print(f"{entropy_level:<10.2f} | {e_in:<10.2f} | {e_out:<10.4f} | {recovery:<15.4f}")

if __name__ == "__main__":
    # Execute simulation
    run_neuro_simulation()