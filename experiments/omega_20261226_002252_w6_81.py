import numpy as np

def simulate_shield_regeneration(cycles, radiation_dose_g):
    # Efficiency constant < 0.95
    efficiency = 0.92
    
    # Material properties
    initial_structural_integrity = 100.0 # percentage
    degradation_per_cycle = 2.5 # damage from mechanical stress
    regeneration_rate = 1.8 # biological repair rate per cycle
    
    current_integrity = initial_structural_integrity
    
    results = []
    
    for i in range(cycles):
        # Stress impact (mechanical)
        stress = degradation_per_cycle * (1 + (radiation_dose_g / 1000))
        
        # Repair mechanism (Biological + Chemical)
        repair = regeneration_rate * efficiency
        
        current_integrity -= stress
        current_integrity += repair
        
        # Cap at 100
        current_integrity = min(100.0, max(0.0, current_integrity))
        results.append(current_integrity)
        
    return results

# Simulation parameters
cycles = 20
radiation = 500 # mSv
integrity_log = simulate_shield_regeneration(cycles, radiation)

print("Cycle | Structural Integrity (%)")
for i, val in enumerate(integrity_log):
    print(f"{i+1:02d}    | {val:.2f}")

print("\nFinal efficiency metrics:")
print(f"Total loss at cycle {cycles}: {100 - integrity_log[-1]:.2f}%")