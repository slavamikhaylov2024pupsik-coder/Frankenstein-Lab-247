import numpy as np

def simulate_energy_yield(temperature_k, irradiance_w_m2):
    # Physics parameters: 2D antiferromagnetic transition efficiency
    # Efficiency is limited by thermal fluctuations and material entropy
    # Energy conversion equation: P = eta * (sigma * T^4 + I)
    
    sigma = 5.67e-8
    base_efficiency = 0.22  # Biological-Metamaterial coupling limit
    
    # Magnetic recovery stage factor (from FePSe3 research)
    magnetic_gain = 1.0 + (0.15 * np.exp(-(temperature_k - 200)**2 / 500))
    
    # Calculate output power density
    thermal_input = sigma * (temperature_k**4)
    total_input = thermal_input + irradiance_w_m2
    
    efficiency = base_efficiency * magnetic_gain
    
    if efficiency > 0.95:
        efficiency = 0.949
        
    power_output = total_input * efficiency
    return power_output, efficiency

# Simulation run
temps = [280, 300, 320]
irradiance = 1000
for t in temps:
    power, eff = simulate_energy_yield(t, irradiance)
    print("Temp:", t, "K | Power Output:", round(power, 2), "W/m2 | Efficiency:", round(eff, 4))