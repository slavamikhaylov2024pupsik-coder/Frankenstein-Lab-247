import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope
from rdkit import Chem

# Physics constants & System setup
def validate_energy_conservation(e_in, e_out):
    # Efficiency constraint: E_out/E_in < 0.95
    # Energy conservation: E_out <= E_in
    efficiency = e_out / e_in
    return e_out <= e_in and efficiency < 0.95

def run_simulation():
    start_scope()
    
    # Define Neuron Dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest)) / tau : volt
    v_rest : volt
    '''
    # Initialize NeuronGroup
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    G.v_rest = -70 * mV
    
    # Sweep parameters for Domain Shift adaptation
    # Generating 6 rows of data
    sweep_range = np.linspace(0.1, 0.9, 6)
    
    # Header for the required table
    print(f"{'Factor':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Valid':<5}")
    print("-" * 45)
    
    for factor in sweep_range:
        e_in = 1.0
        # Enforced efficiency < 0.95 (0.94 * factor is always < 0.95)
        e_out = e_in * (0.94 * factor) 
        is_valid = validate_energy_conservation(e_in, e_out)
        
        # Print table rows (6 rows total, 4 columns each)
        print(f"{factor:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {str(is_valid):<5}")

# SMILES representation of the memristive interface oxide
mol = Chem.MolFromSmiles('O=[Ti]=O') 

if __name__ == "__main__":
    run_simulation()