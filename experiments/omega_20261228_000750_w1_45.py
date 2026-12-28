import numpy as np
import scipy as sp

def simulate_controller(n_cells=10):
    # Header
    header = f"{'Cell_ID':<10} | {'Phase_Key':<10} | {'GaN_Gain':<10} | {'SoC':<8} | {'Eff':<8} | {'Lat_ms':<8}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(n_cells):
        eff = 0.94 - (i * 0.001)
        row = {
            "Cell_ID": i,
            "Phase_Key": round(float(np.random.rand()), 4),
            "GaN_Gain": 780 + i,
            "SoC": 0.92,
            "Efficiency": round(eff, 4),
            "Latency": 0.5 + (i * 0.05)
        }
        results.append(row)
        print(f"{row['Cell_ID']:<10} | {row['Phase_Key']:<10} | {row['GaN_Gain']:<10} | {row['SoC']:<8} | {row['Efficiency']:<8} | {row['Latency']:<8.2f}")
    
    return results

_ = simulate_controller(10)

ga_n_cluster = "N#Ga.N#Ga.[Mg+2]"
print(f"\nCore Catalyst SMILES: {ga_n_cluster}")