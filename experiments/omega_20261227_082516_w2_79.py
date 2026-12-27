import numpy as np

def simulate_cycle(steps=100):
    sigma = 1.05
    degradation = 0.01
    results = []
    
    for t in range(steps):
        sigma = sigma - (degradation * sigma) + (np.random.normal(0, 0.02))
        efficiency = 94.5 - abs(1.0 - sigma) * 10
        
        results.append([
            t,
            round(sigma, 4),
            round(efficiency, 2),
            round(degradation * t, 4),
            "Rigid" if sigma < 1.0 else "Fluid"
        ])
        
        if sigma < 1.0: degradation *= 0.99
    
    return results

data = simulate_cycle(6)
header = f"{'Step':<6} | {'Branching':<10} | {'Eff %':<8} | {'Degradation':<12} | {'State':<6}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<12} | {row[4]:<6}")

smiles = "C1=CS(=O)(=O)C=C1.C2=CS(=O)(=O)C=C2" 
print(f"\nSubstrate Molecule: {smiles}")