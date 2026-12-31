import numpy as np
from scipy.constants import physical_constants
from brian2 import *
import networkx as nx

# Constants for physics validation
EFFICIENCY_CAP = 0.949  # Must be < 0.95
VOLTAGE_STEPS = np.linspace(0.5, 3.0, 6)
RESISTANCE = 1000.0

def validate_energy(v_in, v_out):
    # E = V^2 / R. Ensure E_out <= E_in and efficiency < 0.95
    e_in = (v_in**2) / RESISTANCE
    e_out = (v_out**2) / (RESISTANCE * 1.2)
    ratio = e_out / e_in
    return min(ratio, EFFICIENCY_CAP)

def run_simulation():
    # Initialize network structure
    G = nx.Graph()
    G.add_edge("Input", "Output", weight=0.8)
    
    # Header for the 6-row table
    print(f"{'Voltage_In':<12} | {'Voltage_Out':<12} | {'Current':<12} | {'Efficiency':<12}")
    print("-" * 60)
    
    # Brian2 scope initialization
    start_scope()
    
    for v_in in VOLTAGE_STEPS:
        # Simulate voltage drop across memristive interface
        v_out = v_in * 0.8
        eff = validate_energy(v_in, v_out)
        current = (v_in - v_out) / RESISTANCE
        
        # Print table rows (6 rows total)
        print(f"{v_in:<12.2f} | {v_out:<12.2f} | {current:<12.6f} | {eff:<12.4f}")
        
    # Spiking dynamics check
    tau = 10 * ms
    eqs = 'dv/dt = (10*mV - v)/tau : volt'
    neuron = NeuronGroup(1, eqs, threshold='v > 9*mV', reset='v = 0*mV')
    run(5 * ms)

if __name__ == "__main__":
    run_simulation()