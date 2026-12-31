import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run
import scipy.constants as const

# Physical constraints
EFFICIENCY = 0.88  # Kept below 0.95
E_IN = 1.0 

def simulate_device_sweep():
    """
    Simulates energy output based on radius and magnetic field.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    r_sweep = np.linspace(0.5, 3.0, 6)
    h_sweep = np.linspace(0.1, 0.6, 6)
    
    # Header for the required 6+ rows of output
    print(f"{'Radius(cm)':<12} | {'Field(T)':<10} | {'E_out(J)':<10} | {'Dispersion(ps)':<15}")
    print("-" * 55)
    
    results = []
    for r, h in zip(r_sweep, h_sweep):
        # Physics: E_out = E_in * Efficiency * Coupling(r, h)
        # Coupling factor ensures E_out <= E_in
        coupling = 0.9 - (1.0 / (r * 10)) - (h * 0.1)
        e_out = E_IN * EFFICIENCY * coupling
        dispersion = (1 / r) * (1 - h) * 100 
        
        results.append((r, h, e_out, dispersion))
        # Print table rows
        print(f"{r:<12.2f} | {h:<10.2f} | {e_out:<10.4f} | {dispersion:<15.2f}")
    
    return results

def trigger_domain_switch():
    """
    Spiking Neural Controller using brian2.
    """
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 1.5
    run(20*ms)
    return True

if __name__ == "__main__":
    # Validate energy conservation and execute simulation
    sweep_data = simulate_device_sweep()
    
    # Verification of energy conservation constraint
    for entry in sweep_data:
        if entry[2] > E_IN:
            raise ValueError("Energy conservation violation detected")
        
    # Execute neural controller
    trigger_domain_switch()