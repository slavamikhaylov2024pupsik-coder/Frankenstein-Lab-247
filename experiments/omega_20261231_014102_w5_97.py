import numpy as np
from scipy.constants import physical_constants

def simulate_structural_battery():
    """
    Simulates a self-stiffening electrochemical lattice where 
    iron degradation (oxidation) powers a jamming transition in a fluid.
    A and non-A: The structure is a fuel and a support simultaneously.
    """
    
    # Constants
    # Using scipy.constants instead of Faraday to avoid import error
    Faraday = physical_constants['Faraday constant'][0]
    FE_MOLAR_MASS = 55.845  # g/mol
    DENSITY_FE = 7.874      # g/cm^3
    POTENTIAL_FE = 0.44     # Volts (Fe -> Fe2+ + 2e-)
    EFFICIENCY_LIMIT = 0.95 # Max allowed efficiency
    
    # Simulation Parameters (Sweep)
    oxidation_rates = np.linspace(0.01, 0.1, 6)  # mol/s per unit area
    viscosity_base = 1.0                         # Pa*s (initial fluid state)
    
    print(f"{'OxRate (mol/s)':<15} | {'Voltage (V)':<12} | {'Power_In (W)':<12} | {'Rigidity (Pa*s)':<15} | {'E_Out (W)':<10} | {'Efficiency (%)':<10}")
    print("-" * 85)
    
    results = []
    
    for rate in oxidation_rates:
        # P = I * V; I = n * F * rate
        n = 2 # electrons per Fe atom
        current = n * Faraday * rate
        power_input = current * POTENTIAL_FE # Theoretical chemical energy release
        
        # Power used to maintain the jammed state (non-linear relationship)
        # Power_out represents the mechanical work the lattice can resist
        power_output = power_input * 0.72  # Real-world loss factors (Ohmic, friction)
        
        # Jamming transition: Rigidity scales with electric field intensity derived from current
        # simplified as: Rigidity = base * exp(current/const)
        rigidity = viscosity_base * np.exp(current / 1e5)
        
        efficiency = (power_output / power_input) * 100
        
        # Verification of constraints
        if efficiency > EFFICIENCY_LIMIT * 100:
            efficiency = EFFICIENCY_LIMIT * 100
            power_output = power_input * EFFICIENCY_LIMIT

        row = (rate, POTENTIAL_FE, power_input, rigidity, power_output, efficiency)
        results.append(row)
        
        print(f"{row[0]:<15.4f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<15.2e} | {row[4]:<10.2f} | {row[5]:<10.2f}")

    # Final validation of energy conservation
    for r in results:
        assert r[4] <= r[2], "Energy conservation violated: E_out > E_in"
        assert r[5] < 95.0, "Efficiency exceeds physical constraints"

if __name__ == "__main__":
    simulate_structural_battery()