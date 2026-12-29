import numpy as np

def simulate_entropy_oscillator(steps=10):
    data = []
    energy_input = 100.0
    
    for i in range(steps):
        noise = np.random.normal(0, 2.5)
        relaxation = 0.85 * (energy_input - abs(noise))
        efficiency = (relaxation / energy_input) * 100
        
        # Ensure efficiency is strictly less than 95%
        if efficiency >= 95.0:
            efficiency = 94.5
            relaxation = energy_input * 0.945

        data.append([
            i + 1,
            round(energy_input, 2),
            round(abs(noise), 2),
            round(relaxation, 2),
            round(efficiency, 2)
        ])
        energy_input = relaxation + 10
        
    return data

results = simulate_entropy_oscillator(6)
headers = ["Step", "Input_Energy", "Entropy_Loss", "Output_Work", "Efficiency_%"]

# Custom tabular printing without external dependencies
col_widths = [max(len(str(row[i])) for row in [headers] + results) for i in range(len(headers))]
def format_row(row):
    return " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row))

separator = "-+-".join("-" * w for w in col_widths)

print(format_row(headers))
print(separator)
for row in results:
    print(format_row(row))

smiles_prototype = "C1(C(C(C(C(C1O)O)O)O)O)O"
print(f"\nSynthetic Interface SMILES: {smiles_prototype}")