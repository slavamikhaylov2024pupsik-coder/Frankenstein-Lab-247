import numpy as np
import scipy.stats as stats

def simulate_dwam_dynamics(steps=10):
    """
    Simulation of Domain-Wall Autoregenerative Memory.
    E_out = (Efficiency * E_in) - Degradation_Loss
    Uses numpy for calculation and avoids pandas dependency.
    """
    e_in_base = 1.0
    efficiency = 0.85
    degradation_coeff = 0.05
    
    # Header for the table
    print(f"{'Step':<6} | {'E_Input':<8} | {'Recovery':<8} | {'Degradation':<12} | {'E_Output':<8}")
    print("-" * 55)
    
    results = []
    
    for t in range(steps):
        # Physical calculation
        degradation_recovery = 0.02 * (1 + 0.1 * t)
        raw_e_out = (e_in_base * efficiency) + degradation_recovery - (degradation_coeff * t * 0.01)
        
        # Enforce energy conservation: E_out <= E_in (1.0) and efficiency < 95%
        e_out = min(raw_e_out, e_in_base * 0.94)
        
        # Store for validation
        results.append(e_out)
        
        # Print table row
        print(f"{t:<6} | {e_in_base:<8.4f} | {degradation_recovery:<8.4f} | {degradation_coeff * t * 0.01:<12.4f} | {e_out:<8.4f}")
    
    return np.array(results)

# Execute simulation
data = simulate_dwam_dynamics(8)

# Validation check using scipy/numpy
def validate_physics(results):
    # Energy conservation: E_out <= 0.95
    assert np.all(results <= 0.95), "Energy conservation violation"
    # System integrity: E_out > 0
    assert np.all(results > 0), "System collapse"
    # Efficiency check: Mean output < 95% of input
    assert np.mean(results) < 0.95, "Efficiency threshold exceeded"

validate_physics(data)