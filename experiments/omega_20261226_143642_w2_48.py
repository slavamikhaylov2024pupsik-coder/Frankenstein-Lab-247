import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV, volt
from rdkit import Chem

# Parameters for the Flat-Band Graphene/Silica sensor
efficiency = 0.92  # Target efficiency < 95%
conductance_base = 1.2e-6  # Siemens

def simulate_neural_response(contaminant_conc):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.I_ext = (contaminant_conc * efficiency) * volt
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

concentrations = np.linspace(0.1, 1.0, 6)
results = []
for c in concentrations:
    spikes = simulate_neural_response(c)
    results.append([c, spikes, spikes * efficiency, conductance_base * (1 + c), 1-efficiency, "Active"])

print(f"{'Conc(nM)':<10} | {'Spikes':<8} | {'Yield':<8} | {'Conductance':<12} | {'Loss':<8} | {'Status'}")
print("-" * 70)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<8} | {row[2]:<8.2f} | {row[3]:<12.2e} | {row[4]:<8.2f} | {row[5]}")

smiles_sensor = "C1=CC=C(C=C1)O[Si](=O)O"
mol = Chem.MolFromSmiles(smiles_sensor)
print(f"\nDevice Interface Molecule: {Chem.MolToSmiles(mol)}")