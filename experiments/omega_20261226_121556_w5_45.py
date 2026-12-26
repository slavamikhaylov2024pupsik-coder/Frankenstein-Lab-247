import numpy as np

def calculate_efficiency():
    n_steps = 10
    # Use lists to store data since pandas is unavailable
    headers = ["Cycle_ID", "Degradation_KJ", "Work_Output_KJ", "Efficiency_Percent", "Entropy_Loss_Percent", "Status"]
    table = []
    
    for i in range(n_steps):
        degradation_energy = 500.0 - (i * 2.5)
        pump_work = 420.0 - (i * 3.1)
        efficiency = (pump_work / degradation_energy) * 100
        entropy_loss = 100 - efficiency - 5.0
        
        row = [
            i + 1,
            round(degradation_energy, 2),
            round(pump_work, 2),
            round(efficiency, 2),
            round(entropy_loss, 2),
            "Stable" if efficiency < 95 else "Critical"
        ]
        table.append(row)
        
    return headers, table

headers, data = calculate_efficiency()

# Print formatted table
print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<15} {headers[3]:<20} {headers[4]:<20} {headers[5]:<10}")
print("-" * 95)
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<20} {row[4]:<20} {row[5]:<10}")

polystyrene_oxidized = "CC(c1ccccc1)CC(c1ccccc1)CC(c1ccc(O)cc1)C(=O)O"
print(f"\nInterface Molecule SMILES: {polystyrene_oxidized}")