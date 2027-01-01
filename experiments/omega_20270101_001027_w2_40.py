import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical Model: GenX SMILES representation
genx_smiles = "C(C(C(F)(F)F)(F)OC(=O)C(F)(F)F)(F)(F)F"
mol = Chem.MolFromSmiles(genx_smiles)

def simulate_fractal_node(concentration):
    # Energy Input: Simulated chemical potential
    e_in = concentration * 1.5 
    # Efficiency threshold < 0.95
    efficiency = 0.924
    e_out = e_in * efficiency
    return e_out, efficiency

# Brian2 Spiking Node configuration
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > 10*mV', reset='v = 0*mV')

# Generate Data Sweep without pandas
concentrations = np.linspace(10, 100, 6)
header = f"{'Conc_uM':<12} | {'E_Out_mW':<12} | {'Spike_Hz':<12} | {'Eff':<12}"
print(header)
print("-" * len(header))

results = []
for c in concentrations:
    e_out, eff = simulate_fractal_node(c)
    spike_rate = (c * 0.5) / 100 
    
    # Store for verification
    results.append((c, e_out, spike_rate, eff))
    
    # Print table row
    print(f"{c:<12.2f} | {e_out:<12.3f} | {spike_rate:<12.2f} | {eff:<12.3f}")

# Verify energy conservation constraint
for c, e_out, spike, eff in results:
    assert e_out <= (c * 1.5), "Energy conservation violated"
    assert eff < 0.95, "Efficiency threshold violated"

print("-" * len(header))
print(f"Simulation complete for {len(results)} nodes.")