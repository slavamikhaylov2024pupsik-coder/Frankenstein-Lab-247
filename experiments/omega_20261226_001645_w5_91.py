import numpy as np

def simulate_bio_repair(days, initial_integrity, ph_level):
    # k_repair represents the bio-calcification rate dependent on Extremophile metabolism
    # Efficiency capped at 92% due to metabolic heat dissipation
    # Energy conserved: E_final = E_initial + E_metabolic - E_entropy
    
    efficiency = 0.92
    ph_factor = 1.0 / (1.0 + abs(ph_level - 3.0))
    integrity = initial_integrity
    
    for day in range(days):
        # Calcification energy growth
        repair_increment = (1.0 - integrity) * ph_factor * efficiency * 0.15
        integrity += repair_increment
        # Energy loss via metabolic heat
        integrity -= 0.01 * (1.0 - ph_factor)
        
    return integrity

days = 30
initial = 0.4
ph = 2.5
final = simulate_bio_repair(days, initial, ph)

print(f"Initial Structural Integrity: {initial}")
print(f"Final Structural Integrity after {days} days: {final:.4f}")
print(f"Energy Conversion Efficiency: {0.92 * 100}%")
print(f"System State: {'STABLE' if final > 0.8 else 'CRITICAL'}")