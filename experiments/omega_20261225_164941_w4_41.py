import numpy as np

# Physical simulation of self-healing efficiency
# Initial crack: 1.0mm
# Healing rate based on archaea metabolic activity in basalt matrix
def simulate_self_healing(days, initial_crack_mm):
    # Metabolic activation constant (k)
    k = 0.042
    # Efficiency constant (eta < 0.95)
    eta = 0.88
    
    # Calculate crack reduction over time
    healing_curve = initial_crack_mm * np.exp(-k * np.array(days)) * eta
    return healing_curve

days = np.array([0, 7, 14, 21, 28])
initial_crack = 1.0
results = simulate_self_healing(days, initial_crack)

print("Self-Healing Progress (Crack width in mm):")
for d, r in zip(days, results):
    print(f"Day {d}: {r:.4f} mm remaining")

# Energy conservation check
heat_of_reaction = 120.0 # kJ/mol
efficiency_loss = 1 - 0.88
energy_wasted = heat_of_reaction * efficiency_loss
print(f"Energy dissipation during calcification: {energy_wasted:.2f} kJ/mol")