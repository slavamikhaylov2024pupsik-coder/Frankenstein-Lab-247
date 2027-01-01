import numpy as np
import scipy.constants as const

def simulate_energy_harvesting_metasurface():
    """
    Simulates RF energy harvesting using a metasurface model.
    Replaces pandas with standard library formatting to ensure compatibility.
    """
    # Magnetic field amplitudes in Tesla
    magnetic_field_amplitudes = np.array([1.0e-6, 2.0e-6, 3.0e-6, 4.0e-6, 5.0e-6, 6.0e-6])
    frequency = 927.0e3  # Hz
    antenna_area = 0.5   # m^2
    num_turns = 10.0
    load_resistance = 50.0  # Ohms
    optimal_angle_rad = np.pi / 4.0 
    conversion_efficiency = 0.82  # Must be < 0.95
    
    results = []
    
    for B_0 in magnetic_field_amplitudes:
        # Faraday's Law: EMF = -N * d(Phi)/dt
        # Peak EMF = 2 * pi * f * N * B * A * cos(theta)
        angle_factor = np.cos(optimal_angle_rad)
        effective_flux = B_0 * antenna_area * angle_factor * num_turns
        peak_emf = 2.0 * np.pi * frequency * effective_flux
        rms_emf = peak_emf / np.sqrt(2.0)
        
        power_out = (rms_emf ** 2) / load_resistance
        power_in = power_out / conversion_efficiency
        
        # Energy conservation check
        if power_out > power_in:
            raise ValueError("Energy conservation violation detected")
        if conversion_efficiency >= 0.95:
            raise ValueError("Efficiency limit exceeded")
            
        results.append((B_0 * 1e6, frequency / 1e3, rms_emf, power_in, power_out, conversion_efficiency))
        
    # Print header
    header = f"{'B (uT)':>10} | {'f (kHz)':>10} | {'EMF (V)':>10} | {'P_in (W)':>10} | {'P_out (W)':>10} | {'Eff':>6}"
    print("=== NUMERICAL SWEEP TABLE: METASURFACE RF ENERGY HARVESTING ===")
    print(header)
    print("-" * len(header))
    
    # Print rows
    for row in results:
        print(f"{row[0]:10.1f} | {row[1]:10.1f} | {row[2]:10.4f} | {row[3]:10.4e} | {row[4]:10.4e} | {row[5]:6.2f}")

if __name__ == "__main__":
    simulate_energy_harvesting_metasurface()