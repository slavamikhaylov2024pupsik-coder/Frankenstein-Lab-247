import numpy as np

def simulate_self_healing(initial_integrity, damage_factor, magnetic_flux_density):
    # Efficiency threshold < 95% due to entropy and dissipation
    # E = Efficiency, I = Integrity
    efficiency_limit = 0.95
    
    # Physics formula: healing rate depends on magnetic alignment of FePSe3 particles
    # dI/dt = alpha * B * (1 - I) - decay
    alpha = 0.08  # Material responsiveness coefficient
    decay = 0.01  # Environmental degradation
    
    current_integrity = initial_integrity - damage_factor
    
    # Simulation of autonomous repair over 10 cycles
    for cycle in range(10):
        recovery = alpha * magnetic_flux_density * (1.0 - current_integrity)
        current_integrity += recovery - decay
        
        if current_integrity > efficiency_limit:
            current_integrity = efficiency_limit
            
    return current_integrity

# Simulation Parameters
initial = 1.0
damage = 0.35
field = 2.5 # Tesla

final_strength = simulate_self_healing(initial, damage, field)

print("Simulation Results:")
print(f"Initial Structural Integrity: {initial * 100}%")
print(f"Post-Damage Integrity: {(initial - damage) * 100}%")
print(f"Restored Integrity after 10 Cycles: {final_strength * 100:.2f}%")
print(f"System Efficiency: {final_strength/1.0 * 100:.2f}%")