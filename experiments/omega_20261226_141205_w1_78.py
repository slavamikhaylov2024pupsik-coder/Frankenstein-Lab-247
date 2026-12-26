import numpy as np
from scipy.stats import entropy

def elom_cycle_metrics(n_cycles=6):
    data = []
    lattice_energy = 100.0
    degradation_rate = 0.12
    
    header = f"{'Cycle':<8} | {'Fusion_Yield':<14} | {'Repair_Cost':<12} | {'Net_Eff_Pct':<12} | {'Lattice_Integrity':<18}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_cycles):
        flux_factor = 1.0 - (degradation_rate * (i + 1))
        fusion_yield = (0.85 * np.exp(-1.5 * degradation_rate)) * flux_factor
        repair_cost = degradation_rate * 0.92
        net_efficiency = (fusion_yield - repair_cost) * 100
        
        lattice_energy -= (degradation_rate * 5)
        lattice_energy += (fusion_yield * 20)
        
        row = [i+1, round(fusion_yield, 4), round(repair_cost, 4), 
               round(net_efficiency, 2), round(lattice_energy, 2)]
        
        print(f"{row[0]:<8} | {row[1]:<14} | {row[2]:<12} | {row[3]:<12} | {row[4]:<18}")
        data.append(row)
        
    return data

results = elom_cycle_metrics(6)

smiles_struct = "[Pd]12[Ni]3[Pd]1[C@@H](C(=O)O)N3C2" 
print(f"\nStabilized Structural Interface (SMILES): {smiles_struct}")