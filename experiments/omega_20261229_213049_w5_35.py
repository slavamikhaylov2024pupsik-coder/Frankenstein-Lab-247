import numpy as np

def simulate_metamaterial_cycle(steps=6):
    efficiency = 0.92
    e_in = 1.0
    
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'E_In':<8} | {'E_Out':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        degradation_rate = 0.05 + (i * 0.02)
        e_gen = degradation_rate * 0.1
        e_out = (e_in + e_gen) * efficiency
        
        row_str = f"{i+1:<8} | {round(degradation_rate, 3):<12} | {round(e_in, 3):<8} | {round(e_out, 3):<8}"
        print(row_str)
        
        if degradation_rate > 0.2:
            e_in = 1.0
        else:
            e_in = e_out

simulate_metamaterial_cycle(6)

smiles_backbone = "c1ccc(Sc2ccc(S)cc2)cc1" 
print(f"\nBackbone SMILES: {smiles_backbone}")
print("Simulation status: OPERATIONAL")