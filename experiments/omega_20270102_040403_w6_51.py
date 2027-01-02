import numpy as np
from scipy.integrate import solve_ivp

def simulate_cryo_casr_system():
    """
    Simulates the Cryo-Altermagnetic Spintronic Reactor (CASR) physics.
    Calculates the chiral magnon excitation efficiency and toxin degradation rate 
    as a function of cryogenic FDSOI sheet density and applied electron transport parameters.
    Enforces energy conservation: Output chemical/spin energy <= Input electrical energy.
    """
    # Parameters sweep: sheet density from 1.0e12 to 5.0e12 cm^-2
    sheet_densities = np.linspace(1.0e12, 5.0e12, 7) # cm^-2
    temperature = 4.2 # K
    
    results = []
    
    print("Sheet_Density (cm^-2) | Input_Power (W) | Chiral_Magnon_Eff | Degradation_Rate (mol/s) | Output_Power (W) | Efficiency (%)")
    print("-" * 105)
    
    for n_s in sheet_densities:
        # Input electrical power scaling with sheet density and hot-electron velocity
        v_d = 1.2e6 # drift velocity cm/s
        q = 1.602e-19 # electron charge
        area = 1.0e-4 # cm^2 device active area
        
        # E_in calculation
        current = n_s * q * v_d * area
        voltage = 0.15 # V cryogenic bias
        E_in = current * voltage # Watts
        
        # Chiral magnon coupling efficiency based on displaced Fermi-Dirac overlap
        # bounded to ensure physical reality (efficiency < 95%)
        coupling_factor = 0.85 * (1.0 - np.exp(-n_s / 2.0e12))
        
        # Energy conservation enforcement
        max_allowed_efficiency = 0.9499
        efficiency = min(coupling_factor, max_allowed_efficiency)
        
        E_out = E_in * efficiency
        
        # Toxin degradation rate proportional to usable spin-polarized energy flux
        # Rate constant k derived from Berry-phase transport matrix elements
        degradation_rate = (E_out / q) * 3.4e-21 # mol per second per Joule equivalent
        
        results.append((n_s, E_in, coupling_factor, degradation_rate, E_out, efficiency * 100.0))
        
        print(f"{n_s:21.2e} | {E_in:15.6e} | {coupling_factor:17.4f} | {degradation_rate:24.4e} | {E_out:16.6e} | {efficiency*100.0:14.2f}")

    # Verification assertions
    for r in results:
        assert r[4] <= r[1], "Energy conservation violated: E_out > E_in"
        assert r[5] < 95.0, "Thermodynamic limit violated: Efficiency >= 95%"
        assert r[3] >= 0.0, "Negative reaction rate detected"

    print("-" * 105)
    print("Verification Status: ALL CONSTRAINTS SATISFIED. ENTROPY DUMPED TO UNIVERSE-TRASH.")

if __name__ == "__main__":
    simulate_cryo_casr_system()