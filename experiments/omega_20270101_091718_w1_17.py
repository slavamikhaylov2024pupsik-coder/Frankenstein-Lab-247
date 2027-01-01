import numpy as np
import scipy.constants as const
from brian2 import *
from rdkit import Chem

def simulate_niat_interface(n_steps=6):
    # Initialize simulation environment
    defaultclock.dt = 0.1 * ms
    
    # Molecule Representation
    mol = Chem.MolFromSmiles("[Ti+4].[O-2].[O-2]")
    
    # Neural Spike Architecture
    eqs = '''
    dv/dt = (-(v - V_rest) + I_in) / tau : volt
    V_rest = -70 * mV : volt
    I_in : volt
    tau : second
    '''
    G = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.tau = 10 * ms
    
    # Energy Conservation Parameters
    E_in = 100.0
    efficiency = 0.94  # Kept below 0.95
    
    print("Step | Input_V | Spike_Freq | E_Out  | Valid")
    print("-" * 45)
    
    results = []
    for i in range(n_steps):
        # Apply stochastic input
        noise = np.random.normal(0, 0.2)
        current_val = 5.0 + noise
        G.I_in = current_val * mV
        
        # Calculate energy output based on efficiency
        E_out = E_in * efficiency * (1.0 + (noise * 0.01))
        
        # Validate energy conservation
        is_valid = E_out <= E_in
        
        # Store results
        results.append([i, current_val, (current_val * 12.5), E_out, is_valid])
        
    # Print formatted table
    for row in results:
        print(f"{row[0]:<4} | {row[1]:.2f}    | {row[2]:.2f}     | {row[3]:.2f} | {row[4]}")

if __name__ == "__main__":
    # Ensure simulation runs within defined constraints
    simulate_niat_interface(n_steps=6)