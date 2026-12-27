import numpy as np
from scipy.optimize import minimize

# 1. Physical Parameters & Hashin-Shtrikman Bounds for Composite Moduli
K1, G1 = 12.0, 5.0  # Bulk and shear moduli of phase 1 (Epoxy/Glass matrix)
K2, G2 = 2.5, 1.0   # Bulk and shear moduli of phase 2 (Degrading microplastic/fluid interface)
volume_fractions = np.linspace(0.1, 0.9, 6)

def hashin_shtrikman_bounds(v2):
    v1 = 1.0 - v2
    # Lower and upper bounds for effective bulk modulus K*
    K_lower = K1 + v2 / (1.0/(K2 - K1) + v1/(K1 + 4.0*G1/3.0))
    K_upper = K2 + v1 / (1.0/(K1 - K2) + v2/(K2 + 4.0*G2/3.0))
    
    # Lower and upper bounds for effective shear modulus G*
    G_lower = G1 + v2 / (1.0/(G2 - G1) + 2.0*v1*(K1 + 2.0*G1) / (5.0*G1*(K1 + 4.0*G1/3.0)))
    G_upper = G2 + v1 / (1.0/(G1 - G2) + 2.0*v2*(K2 + 2.0*G2) / (5.0*G2*(K2 + 4.0*G2/3.0)))
    return K_lower, K_upper, G_lower, G_upper

# 2. Effective Aperture Degradation & Energy Harvesting Efficiency Simulation
def degradation_harvest_efficiency(v2, degradation_factor):
    # Modeling effective aperture loss due to reactive near-field coupling & material aging
    # Efficiency must strictly be < 95%
    base_eff = 90.0 * np.exp(-0.2 * degradation_factor)
    composite_boost = 5.0 * (1.0 - v2)
    total_eff = np.clip(base_eff + composite_boost, 40.0, 92.5)
    return total_eff

# 3. Generate Data for Inspection without pandas
data = []
for vf in volume_fractions:
    deg_factor = 1.5 * vf
    kl, ku, gl, gu = hashin_shtrikman_bounds(vf)
    eff = degradation_harvest_efficiency(vf, deg_factor)
    data.append({
        "Volume_Fraction_V2": round(vf, 2),
        "K_Lower_GPa": round(kl, 3),
        "K_Upper_GPa": round(ku, 3),
        "G_Lower_GPa": round(gl, 3),
        "G_Upper_GPa": round(gu, 3),
        "Harvest_Efficiency_Pct": round(eff, 2)
    })

print("=== PARACONSISTENT FUSION: COMPOSITE & HARVESTING METRICS ===")
header = f"{'Volume_Fraction_V2':<20} | {'K_Lower_GPa':<13} | {'K_Upper_GPa':<13} | {'G_Lower_GPa':<13} | {'G_Upper_GPa':<13} | {'Harvest_Efficiency_Pct':<24}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Volume_Fraction_V2']:<20} | {row['K_Lower_GPa']:<13} | {row['K_Upper_GPa']:<13} | {row['G_Lower_GPa']:<13} | {row['G_Upper_GPa']:<13} | {row['Harvest_Efficiency_Pct']:<24}")