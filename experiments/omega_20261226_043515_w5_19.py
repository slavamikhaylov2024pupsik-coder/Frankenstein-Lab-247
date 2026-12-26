import numpy as np

def simulate_degradation_cycle(n_steps=10):
    steps = np.arange(n_steps)
    degradation = 0.05 * steps
    efficiency = 0.94 - (0.02 * steps)
    
    recovery = np.where(degradation > 0.15, 0.04, 0.0)
    final_efficiency = np.clip(efficiency + recovery, 0.70, 0.95)
    
    entropy = degradation
    rigidity = 1.0 - degradation
    fluidity = degradation
    status = ["Stable" if e > 0.8 else "Reconfiguring" for e in final_efficiency]
    
    header = f"{'Step':<6} | {'Entropy':<8} | {'Rigidity':<9} | {'Fluidity':<9} | {'Eff':<6} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{steps[i]:<6} | {entropy[i]:<8.2f} | {rigidity[i]:<9.2f} | {fluidity[i]:<9.2f} | {final_efficiency[i]:<6.2f} | {status[i]}")

simulate_degradation_cycle(8)

smiles_agent = "C1=CC=C(C=C1)N(C2=CC=CC=C2)C3=CC=C(C=C3)C4=CC=CC=C4"
print(f"\nSMILES: {smiles_agent}")