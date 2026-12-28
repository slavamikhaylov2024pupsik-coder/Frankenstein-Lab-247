import numpy as np
import scipy.constants as const

def simulate_paraconsistent_cycle(steps=10):
    time = np.linspace(0, 10, steps)
    mass_initial = 100.0
    degradation_rate = 0.015
    
    mass = mass_initial * np.exp(-degradation_rate * time)
    stress = 50.0 * np.sin(2 * np.pi * time / 3.0) * (mass / mass_initial)
    viscosity = 1e3 * np.exp(-0.1 * time)
    strain_rate = stress / viscosity + np.gradient(stress, time) / 1e2
    voltage_generated = np.abs(stress) * 0.42 + (1.0 - mass / mass_initial) * 5.0
    
    # Healing efficiency strictly < 95%
    efficiency = 88.5 * (1.0 - 0.05 * (time / time[-1]))
    
    data = {
        'Time_s': time,
        'Mass_mg': mass,
        'Stress_kPa': stress,
        'Viscosity_Pa_s': viscosity,
        'Voltage_mV': voltage_generated,
        'Efficiency_pct': efficiency
    }
    return data

results = simulate_paraconsistent_cycle(10)

headers = list(results.keys())
rows = np.array(list(results.values())).T

header_str = " | ".join(f"{h:>15}" for h in headers)
print(header_str)
print("-" * len(header_str))

for row in rows:
    row_str = " | ".join(f"{val:>15.4f}" for val in row)
    print(row_str)