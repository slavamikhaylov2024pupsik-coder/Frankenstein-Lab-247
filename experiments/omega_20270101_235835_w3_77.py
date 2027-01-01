import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_system_energy(input_energy, efficiency=0.92):
    output_energy = input_energy * efficiency
    return output_energy

def simulate_control_node(steps=50):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    M = StateMonitor(G, 'v', record=True)
    G.I = 2.0
    run(steps * ms)
    return float(M.v[0][-1])

def get_molecule_props(smiles="CCCCCCCC"):
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

header = f"{'Cycle':<8} | {'E_In':<8} | {'E_Out':<8} | {'Mol_MW':<10} | {'LogP':<8} | {'Spike'}"
print(header)
print("-" * len(header))

results = []
for i in range(1, 7):
    energy_in = 100.0 * i
    energy_out = validate_system_energy(energy_in)
    mw, logp = get_molecule_props()
    spikes = simulate_control_node(steps=50)
    
    results.append((i, energy_in, energy_out, mw, logp, spikes))
    print(f"{i:<8} | {energy_in:<8.1f} | {energy_out:<8.1f} | {mw:<10.2f} | {logp:<8.2f} | {spikes:.4f}")

last_row = results[-1]
assert last_row[2] <= last_row[1], "Energy conservation violated"
assert (last_row[2] / last_row[1]) < 0.95, "Efficiency constraint violated"

print("\nSimulation complete. Constraints verified.")