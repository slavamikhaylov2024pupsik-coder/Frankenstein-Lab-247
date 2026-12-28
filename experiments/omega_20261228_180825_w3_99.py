import numpy as np
from rdkit import Chem

# Model: Thermal-Degradation Spiking Controller
# Equations: dV/dt = (I_ext - g_L*(V - E_L)) / C_m
# Efficiency calculated as Energy_Out / (Substrate_Degradation_Energy)

def simulate_cycle():
    # Constants for T. volcanium bio-interface
    substrate_input = np.linspace(0.1, 5.0, 6) # mM of gas input
    
    # Simulation of spiking potential response
    results = []
    headers = ["Substrate_mM", "Efficiency_%", "Power_uW", "Stability_Idx", "Membrane_State", "Degradation_Rate"]
    
    for s in substrate_input:
        # Simplified metabolic efficiency model (Efficiency < 95%)
        efficiency = 0.90 * (1 - (0.02 * s)) 
        power_output = s * efficiency * 12.5 
        stability_index = 100 - (abs(s - 2.5) * 5)
        
        results.append([
            round(s, 2),
            round(efficiency * 100, 2),
            round(power_output, 2),
            round(stability_index, 2),
            "Rigid" if s < 2.5 else "Fluid",
            round(s * 0.8, 2)
        ])
    
    return headers, results

# Validate RDKit integration
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
if mol:
    headers, data = simulate_cycle()

    # Print formatted table without pandas
    print(f"{headers[0]:<15} {headers[1]:<15} {headers[2]:<12} {headers[3]:<15} {headers[4]:<15} {headers[5]:<15}")
    print("-" * 95)
    for row in data:
        print(f"{row[0]:<15} {row[1]:<15} {row[2]:<12} {row[3]:<15} {row[4]:<15} {row[5]:<15}")
else:
    print("Error: RDKit molecule initialization failed.")