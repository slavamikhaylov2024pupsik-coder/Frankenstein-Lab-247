import numpy as np

def simulate_oscillator(n_steps=6):
    data = []
    headers = ["Step", "Toxin_Mg_L", "PCD_Curvature_mm", "THz_Bandwidth_GHz", "System_Efficiency"]
    
    for i in range(n_steps):
        toxin_conc = 100 - (i * 12.5)
        coupling_efficiency = 0.82 - (i * 0.03) 
        thz_bandwidth_ghz = 250 + (i * 15.2)
        
        data.append([
            i + 1,
            round(toxin_conc, 2),
            round(5.0 + (i * 0.4), 2),
            round(thz_bandwidth_ghz, 2),
            round(coupling_efficiency, 3)
        ])
    
    return headers, data

headers, table_data = simulate_oscillator()

# Manual table formatting to avoid external dependencies
def print_table(headers, data):
    fmt = "{:<6} | {:<12} | {:<18} | {:<18} | {:<17}"
    print(fmt.format(*headers))
    print("-" * 80)
    for row in data:
        print(fmt.format(*row))

print_table(headers, table_data)

smiles = "NCCCC(=O)Nc1ccc(cc1)B(O)O"
print(f"\nSynthetic Ligand SMILES: {smiles}")