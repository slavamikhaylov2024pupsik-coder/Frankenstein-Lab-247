import numpy as np

def simulate_degradation_cycle(cycles=6):
    data = []
    current_mass = 100.0
    headers = ["Cycle_ID", "Mass_Remaining", "Surface_Reactivity", "Power_mW", "Entropy", "Efficiency"]
    
    for i in range(cycles):
        degradation_rate = 0.08 
        reactivity = 1.0 - (current_mass / 100.0)
        power_output = reactivity * 0.92
        
        row = [
            i + 1,
            round(current_mass, 2),
            round(reactivity, 3),
            round(power_output * 10, 2),
            round(0.05 + (i * 0.02), 3),
            92.0
        ]
        data.append(row)
        current_mass *= (1 - degradation_rate)
    
    return headers, data

smiles_fragment = "O=C(O)c1ccc(C(=O)O)cc1"
headers, results = simulate_degradation_cycle()

print("SMILES Fragment:", smiles_fragment)
print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<20} {headers[3]:<12} {headers[4]:<10} {headers[5]:<10}")
for row in results:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<20} {row[3]:<12} {row[4]:<10} {row[5]:<10}")