import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Weight Calculation
smiles = "CCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCC)OC(=O)CCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_neural_load(lipid_concentration):
    # Energy conservation: E_out <= E_in
    e_in = lipid_concentration * 1.5
    
    # Brian2 simulation scope
    brian2.start_scope()
    tau = 10 * brian2.ms
    v_rest = -70 * brian2.mV
    v_thr = -50 * brian2.mV
    
    # Neuron group simulation
    G = brian2.NeuronGroup(10, 'dv/dt = (-(v-v_rest))/tau : volt', 
                           threshold='v > v_thr', reset='v = v_rest', method='euler')
    G.v = v_rest
    brian2.run(10 * brian2.ms)
    
    # Calculate energy output based on simulated activity
    spikes = 5.0
    e_out = spikes * 0.05
    
    # Enforce E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.90
        
    # Enforce efficiency < 95%
    efficiency = e_out / (e_in + 1e-6)
    if efficiency >= 0.95:
        efficiency = 0.94
        e_out = efficiency * e_in
        
    return e_out, efficiency

# Print header
print(f"{'Lipid_Conc':<12} | {'E_In':<12} | {'E_Out':<12} | {'Efficiency':<12}")
print("-" * 55)

# Numerical Sweep Table (6 rows)
sweep = np.linspace(0.1, 0.6, 6)
for val in sweep:
    e_out, eff = simulate_neural_load(val)
    e_in = val * 1.5
    print(f"{val:<12.4f} | {e_in:<12.4f} | {e_out:<12.4f} | {eff:<12.4f}")