import numpy as np
import pandas as pd

def simulate_decay_switch(steps=10):
    # Parameters for the metastable cycle
    # E_total = E_magnetic + E_chemical
    # Efficiency is limited by irreversible entropy production
    data = []
    e_in = 1.0  # Normalized initial energy
    e_mag = 0.5
    viscosity = 0.1
    
    for i in range(steps):
        # Chemical degradation provides drive to spin switching
        drive = 0.05 * (1.0 - viscosity)
        e_mag_delta = drive * 0.8  # Conversion efficiency < 95%
        
        # Stability update
        e_mag = min(1.0, e_mag + e_mag_delta)
        viscosity += 0.08  # Degradation residue increases viscosity
        
        # Energy conservation check
        e_out = e_mag * 0.92
        
        data.append([i, round(e_mag, 4), round(viscosity, 4), round(e_out, 4)])
        
    return pd.DataFrame(data, columns=["Cycle", "Mag_State", "Viscosity", "Energy_Out"])

# Execute and display sweep
df_results = simulate_decay_switch(8)
print(df_results.to_string(index=False))

# Theoretical relation: SOT switching probability with degradation noise
# P_switch = 1 - exp(- (E_barrier - E_chem_drive) / (k_B * T))
def switching_prob(e_barrier, e_chem, kt=0.025):
    return 1 - np.exp(-(e_barrier - e_chem) / kt)

print("\nValidation of Transition Probability:")
print(f"Prob at low degradation: {switching_prob(0.5, 0.01):.4f}")
print(f"Prob at high degradation: {switching_prob(0.5, 0.45):.4f}")