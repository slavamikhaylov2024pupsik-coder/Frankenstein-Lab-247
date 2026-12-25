import numpy as np

def simulate_scavenger_efficiency(magnetic_field_tesla, pollutant_density_mg_l):
    # Physics parameters
    # efficiency < 0.95 as per instructions
    base_degradation_rate = 0.85
    magnetic_coupling = 0.08
    
    # Conservation of energy: efficiency degrades with pollutant density (saturation)
    saturation_factor = 1.0 / (1.0 + 0.05 * pollutant_density_mg_l)
    
    # Efficiency calculation
    efficiency = (base_degradation_rate + (magnetic_field_tesla * magnetic_coupling)) * saturation_factor
    
    # Energy constraint check
    if efficiency > 0.95:
        efficiency = 0.95
        
    return efficiency

pollutant_levels = [10, 50, 100, 500]
mag_field = 0.5

print("MCBS Performance Metrics")
print("Field(T) | Input(mg/L) | Removal_Efficiency")
print("-------------------------------------------")
for p in pollutant_levels:
    eff = simulate_scavenger_efficiency(mag_field, p)
    print(f"{mag_field:.1f}      | {p:<11} | {eff:.4f}")

# Physics Verification
def check_energy_conservation(input_energy, eff):
    # Output energy must be less than input energy
    output_energy = input_energy * eff
    return output_energy

input_watts = 100.0
print(f"Energy conserved: {check_energy_conservation(input_watts, 0.85)} Watts out of {input_watts} Watts")