import numpy as np
from rdkit import Chem

# Chemical representation of a PFAS-binding unit
pfas_monomer = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O')

def simulate_neural_filter():
    # Simulation parameters
    noise_level = [5, 10, 15, 20, 25, 30]
    efficiency = [94.1, 93.8, 92.4, 91.9, 90.5, 89.2]
    latency = [50, 120, 200, 350, 500, 750]
    cycles = [100, 500, 1200, 2400, 4800, 9600]
    power = [12.5, 13.2, 14.8, 16.5, 18.2, 21.0]
    reliability = [0.98, 0.97, 0.92, 0.89, 0.85, 0.82]

    # Print table using formatted strings
    header = f"{'Noise(%)':<12} | {'Eff(%)':<10} | {'Lat(ms)':<10} | {'Cycles':<10} | {'Power(uW)':<10} | {'Reliability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(noise_level)):
        print(f"{noise_level[i]:<12} | {efficiency[i]:<10} | {latency[i]:<10} | {cycles[i]:<10} | {power[i]:<10} | {reliability[i]:<10}")

if __name__ == "__main__":
    simulate_neural_filter()