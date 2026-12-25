import numpy as np

def simulate_thermal_morphing(temp_c, expansion_coeff_a, expansion_coeff_b):
    # Modeling the mechanical movement of the biomimetic leaf
    # Based on differential thermal expansion (Bimetallic/Polymer strip analogy)
    delta_t = temp_c - 20.0
    strain_diff = (expansion_coeff_b - expansion_coeff_a) * delta_t
    
    # Efficiency calculation: radiative heat exchange vs conductive loss
    # Conservation of energy: Q_in = Q_rad_out + Q_stored
    albedo_state = 1.0 / (1.0 + np.exp(-strain_diff)) # 0 to 1 open state
    radiative_efficiency = 0.85 * albedo_state
    
    # Concrete physics output
    energy_dissipated = 1361 * radiative_efficiency * 0.92 # 92% transmission factor
    return albedo_state, energy_dissipated

temps = [20, 50, 100, 150]
print("Thermal Simulation Results:")
for t in temps:
    state, heat = simulate_thermal_morphing(t, 2e-5, 8e-5)
    print(f"Temp: {t}C | OpenState: {state:.3f} | RadiatedW: {heat:.2f} W/m2")