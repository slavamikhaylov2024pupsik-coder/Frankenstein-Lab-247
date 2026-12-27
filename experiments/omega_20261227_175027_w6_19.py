import numpy as np

def simulate_cycle(steps=1000):
    np.random.seed(42)
    degradation = np.random.normal(0, 0.5, steps)
    efficiency = []
    
    for i in range(steps):
        gain = 0.92 
        val = (gain * (1 - abs(degradation[i]/10)))
        efficiency.append(val)
    
    return np.array(efficiency)

data = simulate_cycle()

header = f"{'Cycle_Step':<12} | {'State_Rigidity':<15} | {'Degradation_Flux':<17} | {'Net_Efficiency':<14}"
print(header)
print("-" * len(header))

for i in range(6):
    step = i + 1
    rigidity = round(data[i] * 0.9, 4)
    flux = round(data[i] * 0.1, 4)
    eff = round(data[i], 4)
    print(f"{step:<12} | {rigidity:<15} | {flux:<17} | {eff:<14}")

smiles = "C1=CC=C(C=C1)C2=CC=C(C=C2)N(C3=CC=C(C=C3)C4=CC=CC=C4)C5=CC=C(C=C5)C6=CC=CC=C6"
print(f"\nStabilized Molecule SMILES: {smiles}")