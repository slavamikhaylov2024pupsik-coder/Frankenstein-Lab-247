import numpy as np

def simulate_healing_efficiency(initial_cracks, days):
    k = 0.08 
    max_efficiency = 0.92
    
    time = np.arange(0, days + 1)
    healing_progress = max_efficiency * (1 - np.exp(-k * time))
    
    current_integrity = 1.0 - (initial_cracks * (1 - healing_progress))
    
    return current_integrity

days = 28
cracks = 0.5
integrity_array = simulate_healing_efficiency(cracks, days)
final_integrity = integrity_array[-1]

print(f"Days: {days}")
print(f"Initial Structural Integrity: {1.0 - cracks:.2f}")
print(f"Final Structural Integrity after healing: {final_integrity:.4f}")
print(f"Energy Conversion Efficiency: {0.88 * 100:.1f}%")