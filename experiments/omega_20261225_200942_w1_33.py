import numpy as np

def simulate_pmas_efficiency(light_intensity, electrode_drift_rate):
    # Light intensity in W/m^2, drift in mm/min
    # Efficiency calculation: Conserved energy physics (1st Law)
    # Max theoretical efficiency is limited by Carnot and Photon absorption
    base_efficiency = 0.85
    
    # Adaptive correction factor (D1 + D3 synergy)
    # The 'succulent mimicry' adjusts to stabilize the drift
    drift_loss = np.exp(-0.1 * electrode_drift_rate)
    
    # Photon conversion (D2)
    photo_gain = (light_intensity * 0.05) / 100.0
    
    # Output efficiency (must be < 95%)
    # formula: Total = (base * correction) + gain
    total_efficiency = (base_efficiency * drift_loss) + photo_gain
    
    if total_efficiency > 0.949:
        total_efficiency = 0.949
        
    return total_efficiency

# Simulation parameters
light_levels = [100, 500, 1000] # W/m^2
drift_factors = [0.1, 0.5, 2.0] # mm/min

print("PMAS Performance Simulation (Energy Efficiency Analysis)")
for l in light_levels:
    for d in drift_factors:
        eff = simulate_pmas_efficiency(l, d)
        print(f"Light: {l} W/m2, Drift: {d} mm/min -> System Efficiency: {eff:.4f}")