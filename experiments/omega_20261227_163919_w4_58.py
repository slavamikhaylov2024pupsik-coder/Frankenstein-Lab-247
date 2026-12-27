import numpy as np

def simulate_stability(iterations):
    data = []
    rigidity = 0.85
    fluidity = 0.15
    degradation_rate = 0.02
    
    # Header for the table
    header = f"{'Cycle':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Loss_Rate':<10} | {'Stability_%':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(iterations):
        eff = 94.5 - (i * 0.5) - (np.random.normal(0, 1.2))
        row = {
            "Cycle": i + 1,
            "Rigidity": round(rigidity + (i * 0.01), 3),
            "Fluidity": round(fluidity - (i * 0.005), 3),
            "Loss": round(degradation_rate * (1 + i/10), 4),
            "Stability": round(eff, 2)
        }
        data.append(row)
        print(f"{row['Cycle']:<8} | {row['Rigidity']:<10} | {row['Fluidity']:<10} | {row['Loss']:<10} | {row['Stability']:<10}")
    return data

results = simulate_stability(6)

nipam_smiles = "CC(=C)C(=O)NC(C)C"
print(f"\nCore Molecule SMILES: {nipam_smiles}")