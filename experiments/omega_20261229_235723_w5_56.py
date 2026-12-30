import numpy as np
import scipy.integrate as integrate

class CAAEOMSimulator:
    def __init__(self, efficiency=0.88):
        self.eta = efficiency
        self.k_boltzmann = 1.380649e-23
        
    def compute_eo_response(self, E_field, frequency, temperature):
        # Phonon-enhanced dynamic electro-optic response model
        # E_field in V/m, frequency in Hz, temperature in K
        thermal_noise = self.k_boltzmann * temperature
        base_response = 1.5e-12 # Base electro-optic coefficient (m/V)
        
        # Altermagnetic kagome band contribution and phonon resonance enhancement
        omega_ph = 2.5e12 # Phonon resonance frequency
        enhancement_factor = 1.0 / np.sqrt((1.0 - (frequency / omega_ph)**2)**2 + 0.05**2)
        
        # Effective refractive index modulation including adaptation damping
        delta_n = base_response * enhancement_factor * E_field * (1.0 - thermal_noise / 1.0e-18)
        
        # Energy calculation
        e_in = 0.5 * 8.854e-12 * (E_field**2) * 1.0e-9 # Volumetric energy input
        e_out = e_in * self.eta
        
        return delta_n, e_in, e_out

def run_sweep():
    sim = CAAEOMSimulator(efficiency=0.88)
    
    # Sweep parameters: Electric Field (V/m)
    fields = np.linspace(1.0e6, 6.0e6, 6)
    freq = 1.0e11 # 100 GHz operational frequency
    temp = 300.0 # Room temperature
    
    print("Field (V/m) | Freq (Hz) | Temp (K) | Delta_n (-) | E_in (J/m^3) | E_out (J/m^3)")
    print("-" * 75)
    
    results = []
    for f in fields:
        dn, ein, eout = sim.compute_eo_response(f, freq, temp)
        results.append((f, freq, temp, dn, ein, eout))
        print(f"{f:11.2e} | {freq:9.2e} | {temp:8.1f} | {dn:11.4e} | {ein:12.4e} | {eout:12.4e}")
        
    return results

if __name__ == "__main__":
    run_sweep()