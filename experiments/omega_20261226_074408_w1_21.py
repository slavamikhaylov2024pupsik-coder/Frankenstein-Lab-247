import numpy as np
from scipy import stats

def simulate_nsn_efficiency():
    viscosity_range = np.linspace(0.001, 0.05, 6) 
    
    header = f"{'Viscosity':<12} | {'Detect':<8} | {'Map':<8} | {'Toxin':<8} | {'Avg Eff'}"
    print(header)
    print("-" * len(header))
    
    for v in viscosity_range:
        detection_accuracy = 0.98 - (v * 5)
        mapping_fidelity = 0.96 - (v * 2)
        toxin_breakdown_rate = 0.94 - (v * 3)
        
        avg_efficiency = (detection_accuracy + mapping_fidelity + toxin_breakdown_rate) / 3
        
        print(f"{v:<12.4f} | {detection_accuracy:<8.4f} | {mapping_fidelity:<8.4f} | {toxin_breakdown_rate:<8.4f} | {avg_efficiency:.4f}")

# Run performance check
simulate_nsn_efficiency()

smiles_core = "C1(C(C(C(C(O1)OCC2C(C(C(C(O2)O)O)O)O)O)O)O)"
print(f"\nCore Catalyst SMILES: {smiles_core}")