import numpy as np

def simulate_filtration_efficiency(input_concentration, flow_rate, membrane_area):
    # Physical constraints: Efficiency of extraction < 95%
    # K_plant: coefficient derived from ethnobotanical potency
    # D_mof: energy storage capacity factor
    
    k_plant = 0.85
    d_mof = 0.92
    
    # Conservation of mass: output = input - extraction
    # Efficiency is limited by flow_rate vs membrane_area
    flux_efficiency = 1.0 - (flow_rate / (membrane_area * 100))
    total_efficiency = k_plant * d_mof * flux_efficiency
    
    if total_efficiency > 0.95:
        total_efficiency = 0.949
        
    output_concentration = input_concentration * (1.0 - total_efficiency)
    energy_harvested = (flow_rate * 0.1) * d_mof # Joules per liter
    
    return total_efficiency, output_concentration, energy_harvested

input_ppm = 500.0
flow = 5.0
area = 20.0

eff, out, energy = simulate_filtration_efficiency(input_ppm, flow, area)

print("Efficiency Percentage:", eff * 100)
print("Output Contaminant PPM:", out)
print("Harvested Energy per cycle (Joules):", energy)