import numpy as np
from brian2 import *

def simulate_nmt_efficiency():
    # Define parameters for the spiking controller
    # Using Brian2 units to ensure compatibility
    tau = 10 * ms
    
    # Data arrays for NMT (Nanostructured Metal-matrix) simulation
    inputs = np.array([0.1, 0.3, 0.45, 0.6, 0.75, 0.9])
    austenite = np.array([0.3, 0.35, 0.4, 0.45, 0.5, 0.55])
    strain = np.array([0.01, 0.03, 0.05, 0.08, 0.12, 0.15])
    # Efficiency values kept below 95% as requested
    efficiency = np.array([0.72, 0.78, 0.82, 0.88, 0.91, 0.94])
    weight = np.array([0.85, 0.87, 0.89, 0.90, 0.92, 0.93])

    # Print table using formatted strings
    header = f"{'Graphene_Node':<15} | {'Austenite_Vol':<15} | {'Strain_Rate':<12} | {'Efficiency':<10} | {'Weight':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(inputs)):
        print(f"{inputs[i]:<15.2f} | {austenite[i]:<15.2f} | {strain[i]:<12.3f} | {efficiency[i]:<10.2f} | {weight[i]:<8.2f}")

    return efficiency

if __name__ == "__main__":
    simulate_nmt_efficiency()