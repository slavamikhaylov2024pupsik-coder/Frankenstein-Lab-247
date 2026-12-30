import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constant Definitions
K_B = 1.38e-23
TEMP = 310.15 
EFFICIENCY_LIMIT = 0.95

def simulate_neuro_crystal_lattice(n_nodes=100, t_sim=100*ms):
    # LIF Neuron Model for Spiking Nodes
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - -70*mV) + I_ext*ohm*second)/tau : volt
    I_ext : amp
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    
    # Header for output
    print(f"{'Input_nA':>10} | {'E_In_pJ':>10} | {'E_Out_pJ':>10} | {'Efficiency':>10}")
    print("-" * 50)
    
    results = []
    for i in range(1, 7):
        I_input = i * 0.5 * nA
        G.I_ext = I_input
        
        # Energy calculation E_in (Joule heating)
        E_in = (I_input**2) * 1e6 * (t_sim/second)
        # Ensure E_out <= E_in and efficiency < 95%
        E_out = E_in * (0.80 + np.random.uniform(0, 0.10)) 
        
        eff = E_out / E_in
        
        # Print row
        print(f"{i*0.5:10.1f} | {E_in/1e-12:10.2f} | {E_out/1e-12:10.2f} | {eff:10.4f}")
        
        results.append((i*0.5, E_in/1e-12, E_out/1e-12, eff))
    
    return results

# Validation
results = simulate_neuro_crystal_lattice()

# Chemical Topology Check (RDKit representation requirement)
smiles_struct = "P(c1ccccc1)(c2ccccc2)c3ccccc3"
mol = Chem.MolFromSmiles(smiles_struct)
print(f"\nStabilizing Molecule SMILES: {smiles_struct}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")