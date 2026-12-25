import numpy as np

def simulate_morphing_efficiency(mass_kg, magnetic_field_t, temp_k):
    # Constants for FePSe3 phase transition simulation
    T_crit = 120.0
    base_efficiency = 0.92
    
    # Magnetic field energy density influence
    energy_density = (magnetic_field_t**2) / (2 * 4e-7 * np.pi)
    
    # Phase transition logic (physics-based approximation)
    delta_t = abs(temp_k - T_crit)
    phase_factor = np.exp(-delta_t / 50.0)
    
    # Efficiency calculation with conservation
    work_output = mass_kg * 9.81 * (phase_factor * magnetic_field_t)
    thermal_loss = energy_density * 0.08
    
    efficiency = (work_output / (work_output + thermal_loss + 1e-6)) * base_efficiency
    
    return min(efficiency, 0.949)

def main():
    mass = 0.5
    field = 2.5
    temp = 115.0
    
    eff = simulate_morphing_efficiency(mass, field, temp)
    
    print("Simulation Parameters:")
    print("Mass (kg):", mass)
    print("Magnetic Field (T):", field)
    print("Operating Temp (K):", temp)
    print("Calculated System Efficiency:", round(eff * 100, 2), "%")

if __name__ == "__main__":
    main()