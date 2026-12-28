import numpy as np

def simulate_reservoir_degradation(steps=10, decay_rate=0.045, intensity=0.92):
    """
    Simulation of photonic weight evolution under UV-driven degradation.
    Uses numpy for calculation to avoid pandas dependency.
    """
    results = []
    current_weights = np.random.rand(5)
    
    # Header for the table
    header = f"{'Step_T':<10} | {'Mean_Weight':<15} | {'Local_Degradation':<20} | {'Efficiency_Pct':<15}"
    print(header)
    print("-" * len(header))
    
    for t in range(steps):
        degradation = decay_rate * intensity * current_weights
        current_weights -= degradation
        efficiency = 100 * (1 - (t * 0.05)) 
        
        # Print row formatted as a table
        print(f"{t:<10} | {np.mean(current_weights):<15.4f} | {degradation[0]:<20.4f} | {efficiency:<15.2f}")
        
    return results

data = simulate_reservoir_degradation()