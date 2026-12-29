import numpy as np
import scipy.stats as stats

def entropy_engine_sweep(steps=6):
    """
    Simulation of energy degradation cycle using scipy for stochastic variance.
    E_in = Energy absorbed from environment
    E_out = Work done during fluid phase
    E_loss = Entropy dissipation
    """
    results = []
    np.random.seed(42)
    
    # Header for the table
    header = f"{'Cycle':<8} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'E_Loss(J)':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        e_in = 100.0 + (i * 5.0)
        
        # Efficiency strictly < 0.95, modeled with slight thermal noise
        base_eff = 0.80 + (0.02 * (i % 6))
        noise = np.random.normal(0, 0.005)
        efficiency = min(base_eff + noise, 0.949)
        
        e_out = e_in * efficiency
        e_loss = e_in - e_out
        
        # Store as list for validation
        results.append([i + 1, e_in, e_out, e_loss, efficiency])
        
        # Print row
        print(f"{i+1:<8} | {e_in:<10.2f} | {e_out:<10.2f} | {e_loss:<10.2f} | {efficiency:<10.4f}")
    
    return np.array(results)

def validate_physics(data):
    # Energy conservation: E_out <= E_in (Column 2 <= Column 1)
    cons_check = np.all(data[:, 2] <= data[:, 1])
    # Efficiency limit: < 0.95 (Column 4)
    eff_check = np.all(data[:, 4] < 0.95)
    
    mean_eff = np.mean(data[:, 4])
    
    if cons_check and eff_check:
        print(f"\nPhysics validation successful: System operating at {mean_eff:.2%} mean efficiency.")
    else:
        print("\nPhysics validation failed: Conservation laws violated.")
    
    return cons_check and eff_check

if __name__ == "__main__":
    # Generate 6 rows of data
    data = entropy_engine_sweep(6)
    validate_physics(data)