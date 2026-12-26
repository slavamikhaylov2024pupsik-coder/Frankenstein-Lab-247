import numpy as np

def simulate_adbm_cycle(time_steps=10):
    t = np.arange(time_steps)
    degradation = 1 - np.exp(-0.15 * t)
    magnetic_moment = np.sin(t * 0.5) * (1 - degradation)
    efficiency = 0.94 * (1 - (0.05 * degradation)) 
    
    data = {
        "Step": t,
        "Degradation_Index": np.round(degradation, 3),
        "Local_Moment_muB": np.round(magnetic_moment, 3),
        "Ionic_Flux_mol_s": np.round(0.85 * degradation + 0.1, 3),
        "System_Stability": np.round(0.99 - (0.04 * degradation), 3),
        "Energy_Efficiency": np.round(efficiency, 3)
    }
    
    keys = list(data.keys())
    header = f"{keys[0]:<6} | {keys[1]:<18} | {keys[2]:<16} | {keys[3]:<16} | {keys[4]:<16} | {keys[5]:<17}"
    print(header)
    print("-" * len(header))
    
    for i in range(time_steps):
        row = f"{data['Step'][i]:<6} | {data['Degradation_Index'][i]:<18} | {data['Local_Moment_muB'][i]:<16} | {data['Ionic_Flux_mol_s'][i]:<16} | {data['System_Stability'][i]:<16} | {data['Energy_Efficiency'][i]:<17}"
        print(row)

simulate_adbm_cycle(6)

smiles_catalyst = "C(C)C.O=[Ru]=O.O" 
print(f"\nCore Catalyst SMILES: {smiles_catalyst}")