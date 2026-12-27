import numpy as np
from scipy import stats

def calculate_efficiency(degradation_level):
    base_eff = 0.94
    loss = 0.15 * (degradation_level ** 2)
    return base_eff - loss

header = f"{'Degradation':<15} | {'Efficiency':<12} | {'SOT_Prob':<10} | {'Status':<6}"
print(header)
print("-" * len(header))

for deg in np.linspace(0.01, 0.5, 6):
    eff = calculate_efficiency(deg)
    sot_prob = 0.5 * (1 - np.exp(-deg * 10))
    status = "OK" if eff < 0.95 else "HIGH"
    print(f"{deg:<15.4f} | {eff:<12.4f} | {sot_prob:<10.4f} | {status:<6}")

smiles_interface = "NCCS[Au]"
print(f"\nInterface Material SMILES: {smiles_interface}")