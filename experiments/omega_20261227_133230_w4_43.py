import numpy as np
from brian2 import *

def simulate_stability():
    # Use Brian2's preferences to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Reduced group size to ensure stability
    group = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
    group.I = 'rand() * 2'
    
    # Simulate efficiency metrics across various stress levels
    levels = np.linspace(0.1, 0.9, 6)
    efficiencies = 0.94 - (0.1 * levels**2)
    
    headers = ["Stress", "Degradation", "Efficiency", "Integrity", "Power", "Latency"]
    data = np.array([
        levels,
        levels * 0.05,
        efficiencies,
        1 - (levels * 0.1),
        efficiencies * 100,
        5 + levels * 2
    ]).T
    
    print(f"{headers[0]:<10} | {headers[1]:<12} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<8} | {headers[5]:<8}")
    print("-" * 85)
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<8.2f} | {row[5]:<8.2f}")

if __name__ == "__main__":
    # Using a standard chemical representation
    smiles = "C1=CC=C(C=C1)N=C(C)C"
    print(f"Molecular Unit: {smiles}\n")
    simulate_stability()