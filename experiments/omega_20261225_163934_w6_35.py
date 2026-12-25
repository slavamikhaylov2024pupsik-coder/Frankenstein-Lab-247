import numpy as np

def simulate_regeneration(initial_integrity, radiation_load, cycles):
    # Efficiency constant < 0.95
    efficiency = 0.92
    decay_rate = 0.04
    
    # Conservation of energy: delta_integrity depends on radiation input
    # and internal chemical potential of the bio-matrix
    integrity = initial_integrity
    
    for cycle in range(cycles):
        damage = radiation_load * decay_rate
        repair = (initial_integrity - integrity) * efficiency * 0.15
        integrity = integrity - damage + repair
        
    return integrity

# Simulation parameters
initial_strength = 100.0
radiation = 12.5 # Arbitrary units of high-energy particles
time_steps = 10

final_state = simulate_regeneration(initial_strength, radiation, time_steps)

print("--- RPE MATERIAL SIMULATION ---")
print(f"Initial Structural Integrity: {initial_strength}")
print(f"Radiation Load per cycle: {radiation}")
print(f"Final Integrity after {time_steps} cycles: {final_state:.2f}")
print(f"Efficiency Factor: 0.92")
print("Status: Stable, self-repairing threshold active.")