import numpy as np

# Physical Simulation: Degradation vs Restoration Cycle
# Material: TiO2-x thin film with Algal-ion catalyst
def calculate_system_stability(t_steps, degradation_rate, recovery_factor):
    """
    Models the memristive filament morphology stability.
    Rigid state = high filament density.
    Fluid state = ion diffusion.
    """
    states = np.zeros(t_steps)
    states[0] = 0.9  # Initial rigid state
    
    for t in range(1, t_steps):
        # Contradiction resolved: Decay (degradation_rate) triggers growth (recovery_factor)
        change = (recovery_factor * (1 - states[t-1])) - (degradation_rate * states[t-1])
        states[t] = np.clip(states[t-1] + change, 0.1, 0.94)
        
    return states

t_steps = 6
deg_rate = 0.08
rec_factor = 0.05

history = calculate_system_stability(t_steps, deg_rate, rec_factor)
efficiency = history * 100
time_steps = np.arange(1, t_steps + 1)
status = ["Rigid", "Hybrid", "Fluid", "Rigid", "Hybrid", "Fluid"]

# Print table using formatted strings instead of pandas
header = f"{'Time_Step':<12} | {'Filament_Density':<18} | {'Efficiency_%':<14} | {'Status':<10}"
print(header)
print("-" * len(header))
for i in range(t_steps):
    print(f"{time_steps[i]:<12} | {history[i]:<18.4f} | {efficiency[i]:<14.2f} | {status[i]:<10}")

# Formula for Memristive Interface Energy-Barrier Modulation
# E = q * V * (1 - exp(-k * t))
def energy_modulation(V, k, t):
    return 1.602e-19 * V * (1 - np.exp(-k * t))

print(f"\nInterface Potential Energy: {energy_modulation(0.5, 0.1, 10):.3e} Joules")