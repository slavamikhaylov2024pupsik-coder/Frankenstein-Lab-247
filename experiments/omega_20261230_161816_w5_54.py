import numpy as np
import scipy.stats as stats

def simulate_entropic_oscillator(steps=10):
    """
    Simulation of energy degradation cycle using numpy and scipy.
    E_out <= E_in (Conservation of Energy)
    Efficiency < 0.95 (Constraint)
    """
    # Initialize state
    e_in = 100.0
    efficiency_target = 0.85
    results = []

    for i in range(steps):
        # Entropy-driven degradation model using scipy distribution
        entropy_loss = stats.uniform.rvs(loc=0.05, scale=0.1)
        
        # Calculate output energy
        e_out = e_in * efficiency_target * (1 - entropy_loss)
        
        # Ensure energy conservation: E_out must be <= E_in
        # If e_out exceeds e_in due to cycle coupling, clamp it
        if e_out > e_in:
            e_out = e_in * 0.94
            
        current_efficiency = e_out / e_in
        
        results.append([
            i + 1, 
            round(e_in, 3), 
            round(entropy_loss, 4), 
            round(e_out, 3), 
            round(current_efficiency, 4)
        ])
        
        # Cycle coupling: energy feedback loop
        e_in = e_out * 1.05
        
    return results

# Execute simulation
data = simulate_entropic_oscillator(8)

# Print header
print(f"{'Cycle':<8} | {'E_In':<10} | {'Entropy':<10} | {'E_Out':<10} | {'Eff':<8}")
print("-" * 60)

# Print table rows
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<8}")

# Constraint Verification
for row in data:
    # Check efficiency < 0.95
    if row[4] >= 0.95:
        raise ValueError("Efficiency constraint violated")
    # Check energy conservation
    if row[3] > row[1]:
        raise ValueError("Energy conservation violation")

print("-" * 60)
print("Simulation status: Operational")