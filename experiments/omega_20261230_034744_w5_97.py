import numpy as np
from scipy.constants import k, e

def simulate_spin_charge_dynamics():
    # Physical constants and parameters
    pressures = np.linspace(10, 100, 10)  # GPa (Ice giant conditions)
    u_interaction = 4.5  # Hubbard U parameter in eV
    t_hopping = 0.5      # Hopping integral in eV
    temperature = 300    # Kelvin
    
    # Core mechanism: Spin-Charge coupling efficiency
    # E_in: Total electrical/magnetic potential energy supplied
    # E_out: Useful signal processing energy (exciton formation)
    
    results = []
    
    for p in pressures:
        # Pressure dissociation model (Simplified D2 core)
        # Higher pressure increases methane dissociation and conductivity
        dissociation_rate = 1 / (1 + np.exp(-(p - 50) / 10))
        
        # Effective band gap modulation by tetrahedral spin waves
        energy_gap = u_interaction - (t_hopping * (p / 20))
        if energy_gap < 0.1: energy_gap = 0.1 # Physical limit
        
        # Conductivity calculation based on D2 dynamics
        sigma = dissociation_rate * np.exp(-energy_gap * e / (k * temperature))
        
        # Efficiency calculation (Must be < 95% due to entropy leakage)
        # Efficiency = (Signal Energy / Input Energy)
        e_in = 1.0 * (p / 10)  # Input energy scales with compression
        entropy_loss = 0.05 * np.log(1 + p) # Entropy from Universe-Trash accumulation
        e_out = e_in * (1 - (energy_gap / u_interaction)) - entropy_loss
        
        if e_out > e_in * 0.94: # Hard enforcement of efficiency limit
            e_out = e_in * 0.94
        
        efficiency = (e_out / e_in)
        
        results.append([p, dissociation_rate, energy_gap, sigma, e_in, e_out, efficiency])
        
    return np.array(results)

def print_report(data):
    header = "{:<10} | {:<12} | {:<10} | {:<12} | {:<8} | {:<8} | {:<10}".format(
        "P (GPa)", "DissocRate", "Gap (eV)", "Sigma (S/m)", "E_in", "E_out", "Efficiency"
    )
    print(header)
    print("-" * len(header))
    
    for row in data:
        print("{:<10.2f} | {:<12.4f} | {:<10.4f} | {:<12.2e} | {:<8.4f} | {:<8.4f} | {:<10.4f}".format(*row))

if __name__ == "__main__":
    simulation_data = simulate_spin_charge_dynamics()
    print_report(simulation_data)