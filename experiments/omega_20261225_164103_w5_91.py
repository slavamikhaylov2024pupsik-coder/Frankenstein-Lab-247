import numpy as np

def simulate_bio_thermal_energy_harvesting(delta_t, cell_density):
    """
    Simulation of energy conversion efficiency.
    Energy output based on extremophile metabolic potential
    modulated by thermodynamic efficiency of the matrix.
    """
    # Constants
    max_theoretical_efficiency = 0.88
    thermal_gradient_conversion = 0.12
    
    # metabolic constant (milliwatts per cm^3)
    metabolic_rate = 0.045
    
    # Efficiency scaling based on physics constraints
    efficiency = max_theoretical_efficiency * (1 - np.exp(-0.01 * delta_t))
    
    # Power density (mW)
    power_out = (cell_density * metabolic_rate) * (efficiency + thermal_gradient_conversion)
    
    return power_out

# Parameters
dt = 250.0  # Temperature gradient in Celsius
density = 500.0  # Cell concentration units
power = simulate_bio_thermal_energy_harvesting(dt, density)

print("System Simulation Results")
print(f"Temperature Gradient: {dt} C")
print(f"Energy Output Density: {power:.2f} mW/cm^3")
print(f"Predicted System Efficiency: {0.88 * 100:.1f} % (Theoretical Max)")