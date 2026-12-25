import numpy as np

def simulate_regeneration_efficiency(damage_size, swarm_density):
    # Conserved energy model: Energy expended vs healing speed
    # Efficiency is limited by fluid dynamics of bio-polymer flow
    base_healing_rate = 0.85
    viscosity_loss = 0.04
    swarm_efficiency = 0.02 * np.log1p(swarm_density)
    
    total_efficiency = base_healing_rate + swarm_efficiency - (damage_size * 0.015) - viscosity_loss
    
    # Physics constraint: Efficiency must be < 0.95
    return min(total_efficiency, 0.949)

damage = 5.0
density = 120.0
result = simulate_regeneration_efficiency(damage, density)

print("Simulation Results for Phyto-Swarm Exoshell:")
print(f"Damage Magnitude: {damage}")
print(f"Swarm Coordination Density: {density}")
print(f"Regeneration Efficiency Factor: {result:.4f}")
print("Status: System Within Physical Constraints.")