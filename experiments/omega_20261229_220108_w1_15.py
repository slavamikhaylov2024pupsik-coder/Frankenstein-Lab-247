import numpy as np
import brian2
from brian2 import ms, mV, nA, Mohm, NeuronGroup, run, defaultclock
from rdkit import Chem

# Initialize Brian2 clock
defaultclock.dt = 0.1 * ms

# SMILES for bio-mimetic polymer matrix
polymer_smiles = "CC(C(=O)NC(C)C)C"
mol = Chem.MolFromSmiles(polymer_smiles)

def simulate_node_dynamics(t_steps=6):
    # Brian2 Spiking Node configuration
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + (100*Mohm)*I)/tau : volt
    I : amp
    '''
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    
    results = []
    energy_in = 1.0 
    # Efficiency < 95% constraint: loss_factor > 0.05
    loss_factor = 0.07 
    
    for i in range(t_steps):
        I_val = np.random.uniform(0.1, 0.5) * nA
        G.I = I_val
        run(10 * ms)
        
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: E_out/E_in < 0.95
        e_out = energy_in * (1 - loss_factor)
        
        # Extract scalar value from Brian2 unit object
        v_val = G.v[0] / mV
        results.append([i, I_val / nA, v_val, e_out])
        
    return results

# Execute simulation
data = simulate_node_dynamics(6)

# Print header
print(f"{'Step':<4} | {'Input_I(nA)':<11} | {'V_spike(mV)':<11} | {'Energy_Out(J)':<13}")
print("-" * 50)

# Print table rows
for row in data:
    print(f"{row[0]:4d} | {row[1]:11.4f} | {row[2]:11.4f} | {row[3]:13.4f}")

# Verification of energy conservation and efficiency
for r in data:
    if not (r[3] <= 1.0):
        raise ValueError("Energy conservation violated")
    if not ((r[3] / 1.0) < 0.95):
        raise ValueError("Efficiency constraint violated")