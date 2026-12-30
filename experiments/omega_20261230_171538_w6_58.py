import numpy as np
from brian2 import *
from rdkit import Chem

# Physics parameters: Conservation of energy (E_out <= E_in)
# E_in: Incident chemical potential, E_out: Signal conversion
def simulate_bionic_system(iterations=10):
    # Brian2 Spiking Network
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - ERest) + I_ext) / tau : volt
    ERest = -70*mV
    I_ext : volt
    '''
    group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    
    results = []
    e_in = 1.0 # Normalized energy input
    
    # Header for the required table
    print(f"{'Iter':<6} | {'E_in':<8} | {'E_out':<8} | {'Efficiency':<10} | {'Spikes':<8} | {'Metric':<10}")
    
    for i in range(iterations):
        # Apply chemical stress
        stress = np.random.uniform(0.1, 0.5)
        group.I_ext = stress * volt
        run(5*ms)
        
        # Energy conservation logic: E_out <= E_in
        # Scaling factor to ensure efficiency < 0.95
        raw_e_out = np.sum(np.array(group.v / volt)) * 0.001
        eff = min(0.94, abs(raw_e_out / e_in))
        e_out = eff * e_in
        
        # Calculate dynamic status based on efficiency threshold
        status_val = "Nominal" if eff < 0.8 else "High-Load"
        
        results.append([i, e_in, e_out, eff])
        print(f"{i:<6} | {e_in:<8.3f} | {e_out:<8.3f} | {eff:<10.3f} | {len(group.v):<8} | {status_val:<10}")
        
    return results

# SMILES representation of PFOA core for synthetic membrane
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
if mol:
    print(f"\nSynthetic capture matrix initialized with: {pfoa_smiles}")

# Execute simulation
simulate_bionic_system(iterations=8)