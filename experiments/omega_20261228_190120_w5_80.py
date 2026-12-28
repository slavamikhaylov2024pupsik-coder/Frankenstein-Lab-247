import numpy as np
from rdkit import Chem

def simulate_diamond_cycle(steps=6):
    e_in = np.linspace(100, 150, steps)
    d_rate = np.array([0.15, 0.14, 0.13, 0.13, 0.12, 0.12])
    
    header = f"{'THz_In':<10} | {'Degrad':<8} | {'Eff':<8} | {'P_Out':<8} | {'Curv':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        eff = 0.94 - (d_rate[i] * 0.5)
        power_out = e_in[i] * eff
        curvature = 15 + (i * 6)
        
        print(f"{e_in[i]:<10.2f} | {d_rate[i]:<8.2f} | {eff:<8.3f} | {power_out:<8.2f} | {curvature:<8}")

mol = Chem.MolFromSmiles("C1C2C3C1C3C2")
print("Simulating Paraconsistent Diamond-Waveguide Cycle:")
simulate_diamond_cycle()