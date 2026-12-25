import numpy as np

def simulate_bio_magnetic_scrubbing(intensity, pressure):
    # Constants for the antiferromagnetic phase transition in FePSe3
    t_critical = 112.0  # Kelvin
    efficiency_base = 0.88 # Below 0.95 constraint
    
    # Simulate metabolic heat input from Aciduliprofundum
    metabolic_energy = 0.12 * np.log1p(pressure)
    
    # Simulate magnetic recovery efficiency under optical pumping
    # Recovery = Efficiency * (1 - (T_current / T_critical))
    current_temp = 95.0 + metabolic_energy
    recovery_factor = efficiency_base * (1 - (current_temp / t_critical))
    
    # Calculate mass removed (mg per cm^2)
    mass_removed = intensity * recovery_factor * 0.45
    
    return round(mass_removed, 4), round(recovery_factor, 4)

# Simulation parameters
pump_intensity = 500.0 # mW/cm^2
env_pressure = 20.0 # MPa

result_mass, result_eff = simulate_bio_magnetic_scrubbing(pump_intensity, env_pressure)

print("Simulation Results:")
print("Magnetic Recovery Efficiency: ", result_eff)
print("Contaminant Removal Rate (mg/cm^2): ", result_mass)
print("System Status: Operational")