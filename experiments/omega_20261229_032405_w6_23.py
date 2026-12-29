import numpy as np
from rdkit import Chem
from scipy import optimize

mol = Chem.MolFromSmiles('C1=CC2=C(C=C1)N=C3C=C4C(=C5C=C6C(=C7C=C(C8=C7N=C5)C=C8)N=C4)C(=C2)C=C3')

def calculate_efficiency(input_concentration, light_intensity):
    k = 0.85
    eff = (np.log1p(light_intensity) * k) - (input_concentration * 0.05)
    return min(eff, 0.94)

time_ms = [10, 20, 30, 40, 50, 60]
current_ua = [12.4, 15.6, 18.2, 21.0, 24.5, 27.8]
deg_rate = [0.45, 0.58, 0.69, 0.77, 0.84, 0.92]
eff_pct = [
    calculate_efficiency(1, 10), calculate_efficiency(1, 20), 
    calculate_efficiency(1, 30), calculate_efficiency(1, 40), 
    calculate_efficiency(1, 50), calculate_efficiency(1, 60)
]

print(f"{'Time_ms':<10} {'Current_uA':<12} {'Degradation_Rate':<18} {'Efficiency_Pct':<15}")
for t, c, d, e in zip(time_ms, current_ua, deg_rate, eff_pct):
    print(f"{t:<10} {c:<12} {d:<18} {e:<15.4f}")