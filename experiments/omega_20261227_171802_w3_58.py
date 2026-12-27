import numpy as np

def simulate_system():
    C_deg = np.linspace(0.1, 5.0, 6)
    V_th = 1.0
    
    potential = 0.5 * np.log1p(C_deg)
    states = ["Rigid" if v > 0.4 else "Fluid" for v in potential]
    efficiency = [min(0.94, (v/V_th) * 0.8) for v in potential]
    
    table_data = []
    for i in range(len(C_deg)):
        table_data.append([
            round(C_deg[i], 2), 
            round(potential[i], 3), 
            states[i], 
            round(efficiency[i], 3)
        ])
    
    headers = ["Degradation_Level", "Membrane_Potential", "Structural_State", "Cycle_Efficiency"]
    
    # Custom formatting without tabulate
    col_widths = [max(len(str(row[i])) for row in table_data + [headers]) for i in range(len(headers))]
    
    def format_row(row):
        return " | ".join(f"{str(val):<{col_widths[i]}}" for i, val in enumerate(row))
    
    sep = "-+-".join("-" * w for w in col_widths)
    
    print(format_row(headers))
    print(sep)
    for row in table_data:
        print(format_row(row))

simulate_system()

smiles_unit = "C=CC1=CC=CC=N1.C(=O)O[C@@H](C)C(=O)O"
print(f"\nActive Monomer Unit: {smiles_unit}")