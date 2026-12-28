import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_nsb_interface():
    # Chemical sensor signal simulation (Molecule: Functionalized PEDOT:PSS)
    mol = Chem.MolFromSmiles('c1(S(=O)(=O)[O-])cc(c2cc(S(=O)(=O)[O-])ccc2)cc1')
    mw = Descriptors.MolWt(mol)
    
    # Simulation of Efficiency vs Stability (Efficiency < 95%)
    data = []
    for i in range(6):
        # Base metrics
        signal_stability = 0.82 + (i * 0.012)
        noise_reduction = 0.94 - (i * 0.02)
        latency_ms = 4.5 + (i * 0.8)
        
        # Efficiency calculation constrained to < 95%
        raw_efficiency = (signal_stability * noise_reduction) * 100
        efficiency = min(raw_efficiency, 94.9)
        
        data.append([i+1, round(signal_stability, 3), round(noise_reduction, 3), round(latency_ms, 2), round(efficiency, 2)])
    
    # Print table
    header = f"{'Run':<5} | {'Stability':<10} | {'NoiseRed':<10} | {'Latency':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

if __name__ == "__main__":
    simulate_nsb_interface()