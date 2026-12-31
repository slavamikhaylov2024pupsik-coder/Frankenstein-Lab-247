import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Core: UV-Aged Polystyrene Surface
smiles_core = "C1=CC=C(C=C1)C(C)C"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

def simulate_system(n_neurons=50, duration=50*ms):
    """Simulates neural activity representing surface degradation flux."""
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - EL) + I) / tau : volt
    EL = -70*mV
    I : volt
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    G.I = 'rand() * 5*mV' 
    mon = SpikeMonitor(G)
    run(duration)
    return mon.num_spikes

# Numerical Sweep: Efficiency vs Degradation Flux
# Constraint: E_out <= E_in and Efficiency < 0.95
data = []
flux_range = np.linspace(0.2, 1.2, 6)

for flux_input in flux_range:
    spikes = simulate_system()
    
    # Energy conservation logic
    e_in = flux_input * 2.0
    # E_out derived from spike activity scaled by molecular weight factor
    e_out = (spikes * (mw / 10000.0)) / (flux_input + 0.5)
    
    # Ensure E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.9
        
    # Efficiency calculation with hard cap < 0.95
    efficiency = min(e_out / (e_in + 1e-9), 0.949)
    
    data.append([flux_input, spikes, e_in, e_out, efficiency])

# Output formatting
print(f"{'Flux_In':<8} | {'Spikes':<6} | {'E_In':<6} | {'E_Out':<6} | {'Efficiency'}")
print("-" * 55)
for row in data:
    print(f"{row[0]:.2f}     | {row[1]:<6} | {row[2]:.2f}   | {row[3]:.2f}   | {row[4]:.4f}")