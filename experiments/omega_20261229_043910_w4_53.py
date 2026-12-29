import numpy as np
from scipy import stats

def simulate_nlo_efficiency():
    np.random.seed(42)
    tau = 0.01
    
    states = ['Static', 'Perturbed', 'Aligned', 'Coherent', 'Phase-Matched', 'Resonant']
    efficiency_base = [0.45, 0.58, 0.62, 0.71, 0.84, 0.90]
    
    results = []
    for i in range(len(states)):
        eff = efficiency_base[i] * (1 - 0.02 * np.random.rand())
        if eff > 0.95:
            eff = 0.94
        results.append([states[i], round(eff * 100, 2), round(eff * 1.5, 3)])
        
    print(f"{'State':<15} | {'Efficiency_%':<12} | {'SHG_Gain_Factor':<15}")
    print("-" * 50)
    for row in results:
        print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<15}")

if __name__ == "__main__":
    smiles = "[Ti+4].[O-2].[O-2].[O-2]"
    print(f"Core Molecule/Dopant SMILES: {smiles}")
    simulate_nlo_efficiency()