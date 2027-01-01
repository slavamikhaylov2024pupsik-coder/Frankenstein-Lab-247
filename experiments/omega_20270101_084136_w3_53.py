import numpy as np
import scipy.stats as stats

def simulate_degradation_cycle(cycles=8):
    """
    Model: E_out = E_in * (efficiency)
    Physics: Material stiffness (S) vs Fluidity (F).
    Constraint: S + F = 1.
    Efficiency < 0.95 enforced.
    """
    efficiency = 0.92
    e_in = 100.0
    s, f = 0.9, 0.1
    
    # Header for output
    print(f"{'Cycle':<8} | {'E_in':<10} | {'E_out':<10} | {'Stiffness':<10} | {'Fluidity':<10}")
    print("-" * 60)
    
    for i in range(cycles):
        # Energy conservation: E_out <= E_in
        e_out = e_in * efficiency
        
        # State transition: degradation increases fluidity
        f = min(0.94, f + 0.12)
        s = 1.0 - f
        
        # Recovery phase
        f = max(0.06, f - 0.04)
        s = 1.0 - f
        
        # Print row data
        print(f"{i+1:<8} | {e_in:<10.2f} | {e_out:<10.2f} | {s:<10.3f} | {f:<10.3f}")
        
        # Entropy loss
        e_in *= 0.95

# Execute simulation
simulate_degradation_cycle(8)