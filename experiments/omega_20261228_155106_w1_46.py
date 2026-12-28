import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.stats import linregress

# Force local execution to avoid environment-specific codegen issues
b2.prefs.codegen.target = 'numpy'

def simulate_neural_interface(chemical_input_flux, interface_efficiency):
    # Re-initialize Brian2 state for each call to ensure stability
    b2.defaultclock.dt = 0.1 * b2.ms
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = chemical_input_flux * interface_efficiency
    
    mon = b2.SpikeMonitor(group)
    b2.run(100 * b2.ms)
    return float(len(mon.t))

# Interface parameters
flux_levels = np.linspace(10, 100, 6)
efficiency = 0.91 

results = []
for f in flux_levels:
    spike_count = simulate_neural_interface(f, efficiency)
    results.append([f, spike_count, efficiency * 100])

print(f"{'Flux_Rate':<15} | {'Spike_Count':<15} | {'Efficiency_%':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<15.2f} | {row[2]:<15.2f}")

polymer_smiles = "C(C(=O)O)C(C(=O)O)C1=CC=C(C=C1)O" 
mol = Chem.MolFromSmiles(polymer_smiles)
if mol:
    print(f"\nValidated Molecule Interface: {Chem.MolToMolBlock(mol).splitlines()[0]}")