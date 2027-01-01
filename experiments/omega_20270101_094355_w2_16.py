import numpy as np
import pandas as pd

# Constants
K_B = 1.38e-23
T = 300
EFFICIENCY_MAX = 0.95

def calculate_energy_dynamics(degradation_rate, chemical_potential):
    """
    Simulates the energy harvest from material degradation
    E_out = (degradation_energy * efficiency) - thermal_loss
    """
    e_degrade = 2.5 # eV per mole of bond break
    thermal_loss = K_B * T * 1e20 # Normalized thermal noise
    e_out = (e_degrade * degradation_rate * 0.90) - thermal_loss
    
    # Enforce energy conservation
    if e_out > e_degrade:
        e_out = e_degrade * EFFICIENCY_MAX
        
    return e_out

def run_simulation():
    # Sweep: degradation rate vs chemical potential shift
    rates = np.linspace(0.1, 1.0, 6)
    data = []
    
    for r in rates:
        mu = 0.1 + (r * 0.4)
        power = calculate_energy_dynamics(r, mu)
        data.append({
            "Degradation_Rate": round(r, 2),
            "Chem_Potential_eV": round(mu, 3),
            "Power_Output_eV": round(power, 4),
            "Stability_Index": round(1.0 - (abs(power - 0.5) / 2.0), 4)
        })
        
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_simulation()