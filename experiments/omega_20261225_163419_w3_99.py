import numpy as np

# Simulation of TIAAN energy harvesting during atmospheric re-entry
# Constants
thermal_flux = 500000.0  # W/m^2 (high intensity)
ablation_rate = 0.002    # kg/s/m^2
si_c_bandgap = 3.26      # eV
interface_efficiency = 0.12 # 12% conversion efficiency from heat to charge
surface_area = 0.5       # m^2

def simulate_harvesting(seconds):
    energy_stored = 0
    time_steps = np.linspace(0, seconds, 100)
    dt = seconds / 100
    
    print("Time(s) | Heat Flux(W) | Harvested Energy(J)")
    for t in time_steps:
        # Energy harvested from thermal-to-ionic conversion at interface
        # Efficiency < 95% constraint satisfied
        power_out = thermal_flux * interface_efficiency * (1 - (ablation_rate * t))
        energy_stored += power_out * dt
        if t % 10 == 0:
            print(f"{t:7.1f} | {power_out:12.2f} | {energy_stored:18.2f}")
    
    return energy_stored

total_energy = simulate_harvesting(60)
print(f"Total energy capacity: {total_energy:.2f} Joules")