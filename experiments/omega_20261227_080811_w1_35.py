import numpy as np
from rdkit import Chem

def simulate_cycle(steps=10):
    headers = ["Step", "Strain", "Degradation", "Repair", "Pulse_Hz", "Stability"]
    data = []
    current_strain = 0.5
    
    for i in range(steps):
        degradation_rate = current_strain * 0.12
        repair_efficiency = 0.88 - (degradation_rate * 0.5)
        pulse_hz = 25.5 + (degradation_rate * 10)
        stability = repair_efficiency / (1 + degradation_rate)
        
        data.append([
            i, 
            round(current_strain, 4), 
            round(degradation_rate, 4), 
            round(repair_efficiency, 4), 
            round(pulse_hz, 2), 
            round(stability, 4)
        ])
        current_strain += 0.05
    
    print(f"{headers[0]:<6} | {headers[1]:<8} | {headers[2]:<12} | {headers[3]:<8} | {headers[4]:<10} | {headers[5]:<8}")
    print("-" * 75)
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<12} | {row[3]:<8} | {row[4]:<10} | {row[5]:<8}")

simulate_cycle(6)

mol = Chem.MolFromSmiles("O=C(O)C1=CC=CC=C1")
if mol:
    print(f"\nSMILES Validation: {Chem.MolToSmiles(mol)}")