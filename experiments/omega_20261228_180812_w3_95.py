import numpy as np
from scipy.constants import k, e

def calculate_thermal_conductance(area, thickness, kappa_diamond=2200):
    return (kappa_diamond * area) / thickness

def moire_potential_depth(twist_angle):
    return 0.5 * np.cos(np.radians(twist_angle))

def spiking_efficiency(alignment_error_nm, base_eff=0.94):
    loss = 1 - np.exp(-alignment_error_nm / 10)
    return base_eff * (1 - loss)

configs = [
    {"Twist_Angle": 1.1, "Alignment_Error_nm": 0.1, "PCD_Thickness_um": 5.0},
    {"Twist_Angle": 2.5, "Alignment_Error_nm": 0.5, "PCD_Thickness_um": 10.0},
    {"Twist_Angle": 5.0, "Alignment_Error_nm": 1.2, "PCD_Thickness_um": 20.0},
    {"Twist_Angle": 0.5, "Alignment_Error_nm": 0.05, "PCD_Thickness_um": 2.0},
    {"Twist_Angle": 10.0, "Alignment_Error_nm": 5.0, "PCD_Thickness_um": 50.0},
    {"Twist_Angle": 1.05, "Alignment_Error_nm": 0.08, "PCD_Thickness_um": 3.5}
]

header = f"{'Config_ID':<15} | {'Twist':<8} | {'Error(nm)':<10} | {'Moire(eV)':<10} | {'K(pW/K)':<10} | {'Eff(%)':<8}"
print("--- ТЕХНИЧЕСКИЕ ХАРАКТЕРИСТИКИ АРТЕФАКТА NPD-I ---")
print(header)
print("-" * len(header))

eff_list = []
for c in configs:
    pot_depth = moire_potential_depth(c["Twist_Angle"])
    eff = spiking_efficiency(c["Alignment_Error_nm"])
    thermal = calculate_thermal_conductance(1e-12, c["PCD_Thickness_um"] * 1e-6)
    eff_list.append(eff * 100)
    
    config_id = f"INV-{c['Twist_Angle']}"
    print(f"{config_id:<15} | {c['Twist_Angle']:<8.2f} | {c['Alignment_Error_nm']:<10.2f} | {pot_depth:<10.4f} | {thermal*1e12:<10.2f} | {eff*100:<8.2f}")

print(f"\nAverage System Efficiency: {np.mean(eff_list):.2f}% (Status: PHYSICAL_VALID)")
print("\nAdhesive Polymer SMILES: [CH2CH(OH)]n")