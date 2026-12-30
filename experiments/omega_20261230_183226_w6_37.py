import numpy as np
import scipy.stats as stats

def simulate_entropy_oscillator(steps=10):
    """
    Simulates a thermodynamic oscillator using numpy/scipy.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    e_in = 1.0 
    efficiency = 0.92  # Must be < 0.95
    
    rigidity = 1.0
    fluidity = 0.0
    
    # Header for output
    print(f"{'Step':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'E_Out':<10}")
    print("-" * 45)
    
    results = []
    
    for i in range(steps):
        # TN formalism: aging increases fluidity, mechanical work restores rigidity
        fluidity += 0.12 * (1.0 - fluidity)
        rigidity -= 0.10 * fluidity
        
        # Energy conservation: E_out = E_in * efficiency * state_factor
        # State factor is normalized to ensure E_out <= E_in
        state_factor = (rigidity + fluidity) / 2.0
        e_out = (e_in * efficiency) * state_factor
        
        # Print row
        print(f"{i:<8} | {rigidity:<10.4f} | {fluidity:<10.4f} | {e_out:<10.4f}")
        
        results.append((i, rigidity, fluidity, e_in, e_out))
        
        # Recovery cycle
        if fluidity > 0.6:
            fluidity *= 0.3
            rigidity *= 1.4
            
    return results

# Execute simulation
data = simulate_entropy_oscillator(steps=8)

# Validation logic using numpy
arr = np.array(data)
e_in_col = arr[:, 3]
e_out_col = arr[:, 4]

# Constraint checks
assert np.all(e_out_col <= e_in_col), "Energy violation detected"
assert np.all(e_out_col / e_in_col < 0.95), "Efficiency limit exceeded"

# Final verification print
print("-" * 45)
print(f"Simulation complete. Final state variance: {np.var(arr[:, 1]):.4f}")