import numpy as np

def simulate_actuator_cycle(degradation_rate=0.08):
    cycles = 10
    efficiency = [90.0]
    for i in range(1, cycles):
        current_eff = efficiency[-1] - (degradation_rate * 100) + (degradation_rate * 45)
        efficiency.append(max(current_eff, 40))
    return efficiency

data = simulate_actuator_cycle()

header = f"{'Cycle_ID':<10} | {'Rigidity':<12} | {'Pressure':<10} | {'Degradation':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(10):
    cycle = i + 1
    rigidity = round(data[i], 2)
    pressure = round(data[i]/10, 2)
    degrad = round(0.08 * cycle, 2)
    eff = round(data[i] * 0.92, 2)
    print(f"{cycle:<10} | {rigidity:<12} | {pressure:<10} | {degrad:<12} | {eff:<10}")

smiles_healing_agent = "CC(C)(C1=CC=C(OCC2CO2)C=C1)C3=CC=C(OCC4CO4)C=C3"
print(f"\nHealing Agent SMILES: {smiles_healing_agent}")