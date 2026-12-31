import numpy as np
import scipy.constants as const
import networkx as nx

# Physical parameters for PHS-T architecture
# E_in: Solar flux (W/m2), E_vap: Evaporation enthalpy input (W/m2)
# Efficiency constrained by Carnot limit and material phonon dissipation

def calculate_output(solar_w, evap_w):
    # Conservation of Energy: E_out <= E_in
    # P_out = (Solar * Efficiency_PV) + (Evap * Efficiency_TE) - Entropy_Loss
    eff_pv = 0.22
    eff_te = 0.18
    entropy_coeff = 0.05
    
    total_in = solar_w + evap_w
    p_out = (solar_w * eff_pv) + (evap_w * eff_te) - (total_in * entropy_coeff)
    
    # Efficiency check (must be < 95%)
    efficiency = p_out / total_in if total_in > 0 else 0
    # Enforce efficiency < 95% and energy conservation
    final_eff = min(0.94, efficiency)
    final_out = total_in * final_eff
    
    return round(final_out, 2), round(final_eff, 3)

# Numerical Sweep Table using NumPy instead of Pandas
header = f"{'Solar_W':<10} | {'Evap_W':<10} | {'Power_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

data_rows = []
for solar in range(100, 700, 100):
    for evap in range(50, 350, 50):
        out, eff = calculate_output(solar, evap)
        data_rows.append([solar, evap, out, eff])

# Print at least 6 rows with 4 multi-number columns
for row in data_rows[:12]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Molecular core validator (NetworkX graph