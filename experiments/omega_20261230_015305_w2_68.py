import numpy as np
import scipy.integrate as integrate

def degradation_waveguide_simulation():
    # Simulation parameters for Autocatalytic Degradation-Powered Terahertz Waveguide
    time_steps = 100
    t = np.linspace(0, 50, time_steps)
    
    # Initial parameters
    initial_polymer_mass = 1.0  # Normalized
    degradation_rate = 0.021    # 1/hours
    
    # Arrays to store sweep metrics
    mass_array = np.zeros(time_steps)
    e_in_array = np.zeros(time_steps)
    e_out_array = np.zeros(time_steps)
    dispersion_compensation_array = np.zeros(time_steps)
    efficiency_array = np.zeros(time_steps)
    stability_array = np.zeros(time_steps)
    
    current_mass = initial_polymer_mass
    
    for i, step in enumerate(t):
        # Degradation kinetics (First-order decay coupled with autocatalysis)
        degradation_flux = degradation_rate * current_mass * (1.0 + 0.1 * np.sin(step / 5.0))
        current_mass = max(0.0, current_mass - degradation_flux * 0.5)
        
        # Energy input from chemical degradation (Joules equivalent)
        e_in = degradation_flux * 125.4
        
        # THz dispersion compensation efficiency dependent on structural relaxation
        disp_comp = 1.0 - np.exp(-0.5 * (initial_polymer_mass - current_mass))
        
        # Useful THz output energy (Strictly bounded by thermodynamics, efficiency < 0.95)
        raw_conversion_efficiency = 0.78 + 0.05 * np.cos(step / 3.0)
        e_out = e_in * raw_conversion_efficiency
        
        # Ensure strict energy conservation rule: E_out <= E_in and efficiency < 95%
        if e_out > e_in * 0.95:
            e_out = e_in * 0.949
            
        eff = (e_out / e_in) if e_in > 0 else 0.0
        stability = current_mass / initial_polymer_mass
        
        mass_array[i] = current_mass
        e_in_array[i] = e_in
        e_out_array[i] = e_out
        dispersion_compensation_array[i] = disp_comp
        efficiency_array[i] = eff
        stability_array[i] = stability

    # Select 6 representative rows for the numerical sweep table output
    indices = np.linspace(0, time_steps - 1, 6, dtype=int)
    
    print("Time(h) | Mass(norm) | E_In(J) | E_Out(J) | Disp.Comp | Eff(%)")
    print("-" * 60)
    for idx in indices:
        print(f"{t[idx]:6.1f} | {mass_array[idx]:10.4f} | {e_in_array[idx]:7.3f} | {e_out_array[idx]:8.3f} | {dispersion_compensation_array[idx]:9.3f} | {efficiency_array[idx]*100:6.2f}%")

if __name__ == "__main__":
    degradation_waveguide_simulation()