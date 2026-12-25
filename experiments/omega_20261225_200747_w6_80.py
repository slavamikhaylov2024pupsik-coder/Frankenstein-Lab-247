import numpy as np

def simulate_swarm_energy(acid_molarity, swarm_count):
    # Efficiency is < 95% due to entropy in proton pump
    base_efficiency = 0.92
    
    # Energy conversion: Nernst potential per drone (Volts)
    # E = (R*T / n*F) * ln(C_out / C_in)
    R = 8.314
    T = 373.0  # High temp environment
    n = 1.0
    F = 96485.0
    potential = (R * T / (n * F)) * np.log(acid_molarity / 0.01)
    
    # Total power output of swarm
    total_power = swarm_count * potential * base_efficiency
    
    # Heat loss calculation
    thermal_loss = (swarm_count * potential) - total_power
    
    return total_power, thermal_loss

molarity = 2.5
drones = 500

power, heat = simulate_swarm_energy(molarity, drones)

print("--- Acid-Swarm Physics Simulation ---")
print(f"Environment Molarity: {molarity} M")
print(f"Total Useful Energy Output: {power:.4f} Watts")
print(f"System Thermal Dissipation: {heat:.4f} Watts")
print(f"System Efficiency: {(power / (power + heat)) * 100:.2f}%")