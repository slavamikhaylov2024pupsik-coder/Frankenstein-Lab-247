import numpy as np

def calculate_performance_metrics():
    # Simulation parameters for a topological soft actuator
    strain = np.linspace(0.05, 0.50, 6)
    
    # Efficiency model: η = (Mechanical_Input - Dissipation) / Mechanical_Input
    base_efficiency = 0.94
    thermal_loss = 0.02 * strain * 10
    degradation_recovery = 0.005 * np.exp(strain)
    
    efficiency = base_efficiency - thermal_loss + degradation_recovery
    conductance = 100 * (1 - strain)
    power_output = 5.2 * (1 - strain**2)
    state = ["Stable", "Stable", "Stable", "Adaptive", "Adaptive", "Active-Flux"]
    
    # Manual table formatting to avoid pandas dependency
    header = f"{'Strain':<10} | {'Eff':<8} | {'Cond(mS)':<10} | {'Power':<8} | {'State'}"
    separator = "-" * 60
    print(header)
    print(separator)
    
    for i in range(len(strain)):
        print(f"{strain[i]:<10.2f} | {efficiency[i]:<8.3f} | {conductance[i]:<10.2f} | {power_output[i]:<8.2f} | {state[i]}")

calculate_performance_metrics()

# Formula for Topological Spin Texture Modulation under Strain
# E_surface = E_0 + beta * epsilon^2 - gamma * (spin_density)
# where epsilon = strain tensor, beta = stiffness, gamma = coupling constant