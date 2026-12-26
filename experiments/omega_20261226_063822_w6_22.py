import numpy as np

def calculate_system_metrics():
    strain = np.linspace(0.01, 0.45, 6)
    base_tau = 0.890
    d_ratio = 5.06
    
    header = f"{'Strain_Level':<15} | {'Lifetime_us':<15} | {'Efficiency_pct':<15}"
    print(header)
    print("-" * len(header))
    
    for s in strain:
        tau = base_tau * (1 + (s * d_ratio))
        efficiency = 94.2 - (s * 15.5)
        print(f"{s:<15.3f} | {tau:<15.3f} | {efficiency:<15.2f}")

calculate_system_metrics()

smiles_interface = "CC(C)C"
print(f"\nInterface Molecule SMILES: {smiles_interface}")