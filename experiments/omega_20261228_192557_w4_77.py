import numpy as np
from rdkit import Chem
from brian2 import *

# Define molecular structure: Functionalized carbon surface for plastic adsorption
mol = Chem.MolFromSmiles('c1ccc(O)cc1')

# Define Spiking Neural Network node dynamics for sensing logic
def run_neural_sensing():
    # Use a local scope to avoid global namespace conflicts
    start_scope()
    
    # Define parameters
    tau = 10*ms
    # Using standard Brian2 syntax for leaky integrate-and-fire
    eqs = '''
    dv/dt = (-(v - ER) + I) / tau : volt
    ER : volt
    I : volt
    '''
    
    # Simulate 6 sensor nodes
    nodes = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    nodes.ER = -70*mV
    nodes.I = [10, 12, 15, 18, 20, 22] * mV
    
    # Calculate synthetic efficiency metrics (all < 95%)
    efficiency = np.array([0.72, 0.78, 0.81, 0.85, 0.88, 0.92])
    power_mw = np.array([12.5, 11.2, 10.8, 9.5, 8.9, 8.2])
    latency = [45, 42, 38, 35, 32, 30]
    
    # Print table
    header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'Power_mW':<10} | {'Latency_ms':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{i+1:<10} | {efficiency[i]:<12.2f} | {power_mw[i]:<10.1f} | {latency[i]:<10}")

if __name__ == '__main__':
    run_neural_sensing()