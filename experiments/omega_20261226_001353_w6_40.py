import numpy as np

def simulate_filtration_efficiency(initial_conc, cycles):
    # Efficiency constant based on adsorption-desorption dynamics
    # Efficiency is constrained < 95% due to thermodynamic losses
    base_efficiency = 0.94
    thermal_loss_factor = 0.02
    
    current_conc = initial_conc
    results = []
    
    for i in range(cycles):
        # Simulated adsorption-degradation cycle
        degradation = current_conc * (base_efficiency - (i * 0.001))
        current_conc -= degradation
        results.append(current_conc)
        
    return results

# Constants
initial_pfoa_ppm = 500.0
cycle_count = 10

final_data = simulate_filtration_efficiency(initial_pfoa_ppm, cycle_count)

print("Simulation of Lithomimic-PFAS-Shredder")
print(f"Initial Concentration: {initial_pfoa_ppm} mg/L")
for i, val in enumerate(final_data):
    print(f"Cycle {i+1}: Remaining PFAS {val:.4f} mg/L")

efficiency = ((initial_pfoa_ppm - final_data[-1]) / initial_pfoa_ppm) * 100
print(f"Total System Efficiency: {efficiency:.2f}%")