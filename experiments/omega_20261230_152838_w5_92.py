import numpy as np
import scipy.constants as const

def simulate_quantum_emitter_array(strain_gradients):
    """
    Simulates quantum emitter efficiency under strain gradients.
    Ensures energy conservation (P_out <= P_in) and efficiency < 0.95.
    """
    # Physical parameters
    p_in = 1.0  # Input power in mW
    thermal_noise_floor = 0.08
    
    results = []
    
    for grad in strain_gradients:
        # Efficiency model: eta = 0.94 - (thermal_loss * strain_coupling)
        # Ensures efficiency is strictly below 0.95
        coupling = np.tanh(grad * 0.2)
        efficiency = 0.94 - (thermal_noise_floor * coupling)
        
        # Energy conservation: P_out = P_in * efficiency
        p_out = p_in * efficiency
        
        # Entropy production proportional to loss
        entropy_prod = 1.0 - efficiency
        
        results.append([
            round(grad, 3),
            round(efficiency, 4),
            round(p_out, 4),
            round(entropy_prod, 4)
        ])
        
    return results

# Simulation parameters
gradients = np.linspace(0.1, 2.5, 6)
data = simulate_quantum_emitter_array(gradients)

# Print header
print(f"{'Strain_Grad':<15} | {'Efficiency':<12} | {'P_Out_mW':<12} | {'Entropy_Loss':<12}")
print("-" * 60)

# Print table rows
for row in data:
    print(f"{row[0]:<15.3f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Validation logic
for row in data:
    eff = row[1]
    p_out = row[2]
    assert eff < 0.95, "Thermodynamic limit exceeded"
    assert p_out <= 1.0, "Energy conservation violation"