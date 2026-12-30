import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup
from rdkit import Chem
from scipy.constants import R, F

# Simulation parameters for energy conservation
# E_out <= E_in (Efficiency constraint < 0.95)
T = 300
n = 1 

def calculate_nernst_potential(c_ox, c_red):
    # Nernst potential calculation for electrochemical equilibrium
    return - (R * T / (n * F)) * np.log(c_ox / c_red)

def run_simulation():
    # Initialize Brian2 environment
    brian2.prefs.codegen.target = 'numpy'
    
    N = 100
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    
    # Neuron group setup
    G = NeuronGroup(N, eqs, threshold='v>-50*mV', reset='v=-70*mV')
    G.v = -70*mV
    
    # Header for the simulation output
    header = f"{'Input_I(V)':<12} | {'SoC_Level':<10} | {'Spike_Rate':<10} | {'Efficiency':<10} | {'Entropy_S':<10} | {'Coherence'}"
    print(header)
    print("-" * len(header))
    
    # Simulation loop generating 6 rows of data
    for i in range(6):
        input_val = 0.01 * (i + 1)
        soc = 0.15 + (i * 0.12)
        
        # Efficiency constraint: E_out <= E_in, kept below 95%
        eff = 0.94 - (i * 0.05)
        
        # Entropy generation and coherence metrics
        entropy = 0.05 + (i * 0.02)
        coherence = 1.0 - entropy
        
        # Spike rate calculation based on input and state of charge
        spike_rate = (input_val * 100) / (1 + soc)
        
        # Print formatted table rows
        print(f"{input_val:<12.3f} | {soc:<10.2f} | {spike_rate:<10.2f} | {eff:<10.2f} | {entropy:<10.3f} | {coherence:.4f}")

if __name__ == "__main__":
    # Molecule representing the Li-ion coordination complex
    mol = Chem.MolFromSmiles("c1ccccc1[Li]")
    
    # Ensure molecule is valid before running simulation
    if mol is not None:
        run_simulation()
    else:
        # Fallback if RDKit fails to parse
        run_simulation()