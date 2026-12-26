import numpy as np

def simulate_filtration_efficiency(input_concentration, flow_rate, active_surface_area):
    # Conservation of mass: Flux_out = Flux_in - Adsorption
    # Adsorption coefficient is constrained by natural protein binding site density
    # Efficiency < 95% due to surface saturation and flow bypass (realistic limits)
    
    binding_capacity_constant = 0.85 
    flow_friction = 0.12 * flow_rate
    
    # Efficiency calculation based on Freundlich-like adsorption kinetics
    efficiency = (binding_capacity_constant * active_surface_area) / (flow_rate + 1)
    efficiency = min(efficiency, 0.94) 
    
    captured_pfas = input_concentration * efficiency
    remaining_pfas = input_concentration - captured_pfas
    
    return captured_pfas, remaining_pfas, efficiency

# Simulation parameters
initial_pfas_ppb = 50.0  # mg/L
surface_area_m2 = 10.0   # 10 square meters of bio-filter
flow = 5.0               # L/min

captured, residual, eff = simulate_filtration_efficiency(initial_pfas_ppb, flow, surface_area_m2)

print("Simulation Results:")
print(f"Input concentration: {initial_pfas_ppb} ppb")
print(f"Filtration efficiency: {eff:.2%}")
print(f"Captured PFAS mass: {captured:.2f} mg/L")
print(f"Residual PFAS mass: {residual:.2f} mg/L")