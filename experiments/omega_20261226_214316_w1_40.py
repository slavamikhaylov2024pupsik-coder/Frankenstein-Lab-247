import numpy as np

def simulate_actuator_performance():
    time_steps = np.arange(0, 100, 10)
    headers = ["Time (ms)", "Degradation Rate", "Efficiency", "Rigidity (Pa*s)", "Recovery Flux"]
    data = []
    
    for t in time_steps:
        degradation_rate = 0.02 + (0.005 * np.sin(t/10))
        efficiency = 0.94 - (degradation_rate * 2)
        structural_viscosity = 1000 * (1 - degradation_rate)
        metabolic_recovery = degradation_rate * 0.8
        
        data.append([t, round(degradation_rate, 4), round(efficiency, 4), 
                     round(structural_viscosity, 2), round(metabolic_recovery, 4)])
    
    print(f"{headers[0]:<12} | {headers[1]:<18} | {headers[2]:<10} | {headers[3]:<15} | {headers[4]:<15}")
    print("-" * 85)
    for row in data:
        print(f"{row[0]:<12} | {row[1]:<18} | {row[2]:<10} | {row[3]:<15} | {row[4]:<15}")

simulate_actuator_performance()

smiles_lce = "C=CC(=O)OCCCOc1ccc(cc1)C(=O)Oc1ccc(cc1)OCC=C"
print(f"\nTarget Molecule SMILES: {smiles_lce}")