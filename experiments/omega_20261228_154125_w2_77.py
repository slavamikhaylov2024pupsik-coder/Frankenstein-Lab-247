import numpy as np

def simulate_metasurface_cycle(steps=10):
    # Modeling the degradation-rebalancing cycle using numpy
    # E_eff: Efficiency of wave transport
    # D_rate: Degradation rate of polymer interface
    
    e_eff = 0.92
    d_rate = 0.05
    
    # Header
    print(f"{'Step':<6} | {'Degradation':<12} | {'Efficiency':<12} | {'Sites':<8} | {'Stability':<10}")
    print("-" * 65)
    
    for t in range(steps):
        d_rate = d_rate * (1.02 - (e_eff * 0.01)) 
        e_eff = e_eff * (1 - d_rate * 0.15) + (d_rate * 0.02)
        
        deg_idx = round(d_rate, 4)
        eff_val = round(e_eff, 4)
        sites = int(d_rate * 1000)
        stab = round(1 - abs(e_eff - 0.88), 4)
        
        print(f"{t:<6} | {deg_idx:<12} | {eff_val:<12} | {sites:<8} | {stab:<10}")

simulate_metasurface_cycle(6)

# SMILES representation of the stabilized degradation interface
print("\nStabilizing Molecule SMILES: C[C@H](C)C1=CC(=C(C(=C1)O)C)O")