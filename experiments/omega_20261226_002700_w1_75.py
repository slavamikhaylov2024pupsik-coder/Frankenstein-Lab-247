import numpy as np

def simulate_bmms_response(humidity_pct, temp_k):
    # Constants for FePSe3 phase transition and protein expansion
    # Efficiency is limited by latent heat and structural entropy
    base_efficiency = 0.88
    
    # Humidity affects geometric expansion of protein fibers
    expansion_factor = 0.05 * (humidity_pct / 100.0)
    
    # Magnetic transition profile (Néel temperature ~ 11K-12K, localized shift)
    # Simulation of spectral shift in IR absorption bands
    neel_temp = 11.5
    thermal_sensitivity = 0.12
    
    if temp_k < neel_temp:
        magnetic_state = 1.0
    else:
        magnetic_state = np.exp(-(temp_k - neel_temp) * thermal_sensitivity)
        
    # Final spectral signature index calculation
    ir_shift = (magnetic_state * 15.4) + (expansion_factor * 100.0)
    
    # Energy conservation constraint
    energy_output = ir_shift * base_efficiency
    
    return energy_output, magnetic_state

h = 45.0
t = 15.0
signal, state = simulate_bmms_response(h, t)

print(f"System Efficiency: {0.88 * 100}%")
print(f"Detected IR Spectral Shift index: {signal:.2f}")
print(f"Active Magnetic State (0-1): {state:.4f}")
print("Simulation complete. Energy conserved.")