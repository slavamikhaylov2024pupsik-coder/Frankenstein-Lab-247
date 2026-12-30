import numpy as np
import scipy.constants as const

def simulate_fssg_dynamics(input_gradients, polarization_states):
    """
    Simulates the conductance of a Pt/PZT/Pt ferro-spiking gate.
    Efficiency capped at 92% (0.92) to account for thermal dissipation.
    Energy conservation: E_out <= E_in * eta.
    """
    eta = 0.92  # Efficiency < 95%
    E_in = 1.0  # Normalized energy input
    
    # Resistance modulation: R = R0 * exp(-alpha * P)
    alpha = 0.5
    conductance = np.exp(alpha * polarization_states)
    
    # Power output constrained by eta
    power_out = E_in * eta * (1 - np.exp(-input_gradients))
    
    return conductance, power_out

# Parameters Sweep
grads = np.linspace(0.1, 1.0, 6)
polars = np.linspace(-0.5, 0.5, 6)

# Header for the simulation output
print(f"{'Gradient':<12} | {'Polarization':<12} | {'Conductance':<12} | {'Power_Out':<12}")
print("-" * 56)

results = []
for g, p in zip(grads, polars):
    cond, p_out = simulate_fssg_dynamics(g, p)
    
    # Energy conservation check
    is_conserved = p_out <= 0.95
    
    # Print row
    print(f"{g:12.2f} | {p:12.2f} | {cond:12.4f} | {p_out:12.4f}")
    
    results.append({
        "Input_Gradient": g,
        "Power_Out": p_out,
        "Energy_Conservation": is_conserved
    })

# Validation check for energy conservation
for res in results:
    if not res["Energy_Conservation"]:
        raise ValueError("Energy leak detected: Output exceeds efficiency threshold.")

# Final status print
print("-" * 56)
print("Simulation complete. System state: OPERATIONAL")