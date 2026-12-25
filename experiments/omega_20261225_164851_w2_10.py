import numpy as np

def simulate_filtration_efficiency(input_conc, cycles):
    # Efficiency starts high, drops as pores saturate, recovers via mimic-folding
    eff_base = 0.94
    decay_rate = 0.03
    recovery_factor = 0.85
    
    current_conc = input_conc
    results = []
    
    for i in range(cycles):
        # Pore saturation reduces efficiency
        saturation = 1 - (1 / (1 + 0.1 * i))
        effective_eff = eff_base * (1 - (saturation * decay_rate))
        
        # Mimic-folding event (mechanical cleaning)
        if i % 5 == 0:
            effective_eff *= recovery_factor
            
        current_conc *= (1 - effective_eff)
        results.append(round(current_conc, 4))
        
    return results

# Simulation parameters
initial_pfoa_ppm = 500.0
sim_cycles = 10
data = simulate_filtration_efficiency(initial_pfoa_ppm, sim_cycles)

print("Cycle | Residual PFOA (mg/L)")
for idx, val in enumerate(data):
    print(f"{idx+1:02d}    | {val}")

# Physical Constraint Check
energy_in = 100.0 # Joules
conversion_efficiency = 0.92
output_work = energy_in * conversion_efficiency
print(f"System Operational Energy: {output_work} Joules")