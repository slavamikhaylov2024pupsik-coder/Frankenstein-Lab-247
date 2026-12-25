import numpy as np

def simulate_self_healing_concrete(damage_ratio, enzyme_concentration):
    # Physics constants
    initial_strength = 50.0  # MPa
    healing_efficiency = 0.85 # < 95% threshold
    
    # Conservation of mass: healed area cannot exceed initial damage
    actual_healing = np.clip(enzyme_concentration * healing_efficiency, 0, damage_ratio)
    
    final_strength = initial_strength * (1 - damage_ratio + actual_healing)
    
    # Thermodynamic constraint
    energy_loss = 0.12 # Energy dissipated during crystal structure rearrangement
    net_efficiency = (actual_healing / damage_ratio) * (1 - energy_loss)
    
    return final_strength, net_efficiency

# Test simulation
damage = 0.30
enzyme = 0.25
strength, eff = simulate_self_healing_concrete(damage, enzyme)

print("Simulation Results:")
print("Final Strength (MPa):", round(strength, 2))
print("Efficiency Factor:", round(eff, 4))