import numpy as np

def simulate_entropy_cycle(cycles=10):
    initial_gain = 783.0
    degradation_rate = 0.02
    recovery_factor = 0.015
    
    data = []
    current_gain = initial_gain
    
    for i in range(cycles):
        harvesting_eff = 0.85 - (i * 0.01)
        current_gain = current_gain * (1 - degradation_rate) + (initial_gain * recovery_factor)
        power_output = current_gain * harvesting_eff
        
        data.append([
            i + 1,
            round(current_gain, 2),
            round(harvesting_eff * 100, 2),
            round(power_output / 10, 2),
            round(0.5 + (i * 0.04), 2),
            round(0.98 - (i * 0.005), 4)
        ])
    
    return data

def print_table(data, headers):
    # Manual table formatting to avoid external dependencies
    fmt = "{:<8} | {:<10} | {:<12} | {:<10} | {:<15} | {:<15}"
    print(fmt.format(*headers))
    print("-" * 80)
    for row in data:
        print(fmt.format(*row))

headers = ["Cycle", "Gain", "Efficiency_%", "Power_uW", "Oxidation_State", "Stability_Index"]
results = simulate_entropy_cycle(6)
print_table(results, headers)

smiles = "CCCCCCCCCC(C(=O)O)CC[Mg]O"
print(f"\nInterface Catalyst SMILES: {smiles}")