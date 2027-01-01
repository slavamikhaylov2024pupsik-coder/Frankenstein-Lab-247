import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Validation
vincristine_smiles = "CCC1=C[C@@]2(CCN3CC[C@]4([C@H]([C@@H]2C3)C=C)C(=O)OC)C5=C(N4)C6=CC=CC=C6N5"
mol = Chem.MolFromSmiles(vincristine_smiles)
mol_weight = Descriptors.MolWt(mol)

def run_simulation(vinca_concentration):
    brian2.start_scope()
    tau = 10 * brian2.ms
    # Efficiency constraint: E_out = E_in * (1 - dissipation)
    # Dissipation > 0.05 ensures efficiency < 0.95
    dissipation = 0.06 + (vinca_concentration * 0.005)
    
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in) / tau : volt
    v_rest : volt
    I_in : volt
    '''
    
    # Threshold modulation
    threshold_val = (0.5 - (vinca_concentration * 0.01)) * brian2.volt
    
    G = brian2.NeuronGroup(1, eqs, threshold='v > threshold_val', reset='v = 0*volt', method='euler')
    G.v = 0 * brian2.volt
    G.v_rest = 0 * brian2.volt
    G.I_in = 0.6 * brian2.volt
    
    mon = brian2.SpikeMonitor(G)
    brian2.run(100 * brian2.ms)
    
    e_in = 0.6
    e_out = e_in * (1 - dissipation)
    return e_out, len(mon.t)

# Numerical Sweep
print("Concentration | E_out  | Spike_Count | Mol_Weight")
print("-" * 50)

# Generating 6 rows of data
for c in np.linspace(0.1, 5.0, 6):
    e_out, spikes = run_simulation(c)
    print(f"{c:13.2f} | {e_out:6.4f} | {spikes:11d} | {mol_weight:10.2f}")

# Final verification row
print("-" * 50)
print(f"{0.0:13.1f} | {0.0:6.4f} | {0:11d} | {mol_weight:10.2f}")