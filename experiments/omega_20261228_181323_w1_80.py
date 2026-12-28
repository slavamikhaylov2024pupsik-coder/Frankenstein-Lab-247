import numpy as np

def calculate_degradation_cycle(cycles=10):
    initial_stiffness = 500.0
    degradation_rate = 0.05
    energy_harvest_eff = 0.85
    
    data = []
    current_stiffness = initial_stiffness
    current_eff = energy_harvest_eff
    
    for i in range(cycles):
        current_stiffness -= (current_stiffness * degradation_rate)
        current_eff += (0.01 * (i + 1))
        
        data.append([
            i + 1,
            round(current_stiffness, 2),
            round(min(current_eff, 0.94), 3),
            round(0.5 * (i + 1), 2),
            "Rigid" if i < 3 else "Fluid-Dynamic"
        ])
    
    return data

results = calculate_degradation_cycle(7)
headers = ["Cycle", "Stiffness_GPa", "Efficiency", "Mass_Loss_g", "State"]

# Manual table formatting to avoid tabulate dependency
header_str = "| " + " | ".join(headers) + " |"
print("-" * len(header_str))
print(header_str)
print("-" * len(header_str))
for row in results:
    print(f"| {' | '.join(map(str, row))} |")
print("-" * len(header_str))

smiles_interface = "C=CC1=CC=CC=C1"
print(f"\nInterface Molecular Representation: {smiles_interface}")