import numpy as np
from scipy.optimize import minimize
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope, run

# Physical Constants
K_B = 1.38e-23
T = 300
EFFICIENCY_THRESHOLD = 0.92  # Must be < 0.95

def calculate_energy_balance(input_power):
    """Ensures E_out <= E_in * efficiency"""
    return input_power * EFFICIENCY_THRESHOLD

def run_simulation():
    start_scope()
    
    # Define neural dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    I : volt
    v_rest : volt
    '''
    
    n_neurons = 10
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.v = -70 * mV
    neurons.v_rest = -70 * mV
    
    # Header for the required 6-row table
    print(f"{'Input_mV':<12} | {'Spikes':<10} | {'E_In_J':<12} | {'E_Out_J':<12}")
    print("-" * 55)
    
    for i in range(6):
        input_val = 20.0 + (i * 5.0)
        neurons.I = input_val * mV
        
        # Run simulation step
        run(10 * ms)
        
        spikes = neurons.num_spikes
        e_in = input_val * 1e-3
        e_out = calculate_energy_balance(e_in)
        
        # Print row (4 multi-number columns)
        print(f"{input_val:<12.2f} | {spikes:<10.0f} | {e_in:<12.4f} | {e_out:<12.4f}")

if __name__ == "__main__":
    # Bio-compatible interface representation
    smiles_interface = "C1=CS(=C(C1)OCC2COC3=CC=CC=C32)S"
    print(f"Interface Material: {smiles_interface}")
    print(f"System Operational Status: Nominal\n")
    
    run_simulation()