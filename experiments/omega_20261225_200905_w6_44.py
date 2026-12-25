import numpy as np

def simulate_thermal_regulation():
    # Efficiency is capped at 92% due to radiative heat loss
    efficiency = 0.92
    
    # Constants
    sigma = 5.67e-8  # Stefan-Boltzmann constant
    area = 2.5       # Effective surface area in m^2
    
    # Simulation parameters
    temp_min = 200.0
    temp_max = 450.0
    steps = 10
    
    temperatures = np.linspace(temp_min, temp_max, steps)
    
    print("Temperature (K) | Emissivity (Eff) | Radiated Power (W)")
    
    for T in temperatures:
        # Logistic function to model biological-like adaptive response
        # Mimics the opening of Cheiridopsis-like windows
        emissivity = 0.15 + (0.85 - 0.15) * (1 / (1 + np.exp(-(T - 325) / 20)))
        
        # Calculate power with efficiency constraint
        radiated_power = efficiency * emissivity * sigma * (T**4) * area
        
        print(f"{T:15.1f} | {emissivity:16.2f} | {radiated_power:18.2f}")

if __name__ == "__main__":
    simulate_thermal_regulation()