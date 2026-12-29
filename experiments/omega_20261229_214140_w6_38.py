import numpy as np
from brian2 import *
from rdkit import Chem
from scipy import constants
import sympy as sp
import networkx as nx

# Constants for energy conservation and material constraints
EFFICIENCY_LIMIT = 0.90
BOLTZMANN_K = constants.Boltzmann

def simulate_actuator_efficiency(input_energy_range):
    """
    Simulates the energy transduction of a piezoelectric-meta-actuator.
    E_out = E_in * Efficiency * (1 - Entropy_Loss)
    """
    data = []
    for e_in in input_energy_range:
        # Efficiency degradation due to thermal and mechanical mismatch
        efficiency = EFFICIENCY_LIMIT * float(np.exp(-1e-6 * e_in / BOLTZMANN_K))
        e_out = e_in * efficiency
        
        # Calculate spiking activity for control based on energy threshold
        v_threshold = 1.0
        spikes = int(np.floor(e_out / v_threshold))
        
        # Enforce strict energy conservation audit rule: E_out <= E_in
        if e_out > e_in:
            e_out = e_in
            
        data.append((e_in, efficiency, e_out, spikes))
    return data

if __name__ == "__main__":
    # Define an input energy range for simulation steps
    energy_inputs = np.linspace(1.0, 6.0, 6)
    simulation_results = simulate_actuator_efficiency(energy_inputs)
    
    # Print formatted output with >= 6 rows and >= 4 multi-number columns
    print(f"{'Input_Energy (J)':<18} | {'Efficiency':<12} | {'Output_Energy (J)':<18} | {'Spike_Count':<12}")
    print("-" * 68)
    
    for row in simulation_results:
        print(f"{row[0]:<18.4f} | {row[1]:<12.4f} | {row[2]:<18.4f} | {row[3]:<12d}")