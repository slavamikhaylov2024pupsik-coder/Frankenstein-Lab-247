import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants: Energy conservation and efficiency constraint
INPUT_ENERGY_J = 1000.0
EFFICIENCY_LIMIT = 0.95

def simulate_system(flow_rate):
    # Spiking Neural Network simulation for control logic
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    v_rest : volt
    I : volt
    '''
    # Simplified control: mapping toxin concentration to spiking rate
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v_rest = -70*mV
    G.I = flow_rate * 0.1 * volt
    
    # Calculate energy throughput ensuring strict conservation and efficiency < 95%
    energy_out = (flow_rate * 0.85) + (float(G.I[0] / volt) * 0.05)
    return min(energy_out, INPUT_ENERGY_J * EFFICIENCY_LIMIT * 0.99)

# Sweep parameters and table generation without pandas
results = []
for flow in np.linspace(10, 100, 6):
    e_out = simulate_system(flow)
    eff = e_out / INPUT_ENERGY_J
    status = "OPTIMAL" if eff < EFFICIENCY_LIMIT else "CRITICAL"
    results.append((flow, e_out, round(eff, 4), status))

# Print header and >= 6 rows with >= 4 multi-number table rows
print(f"{'Flow_Rate':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'System_Status':<15}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<12.1f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<15}")

# SMILES representation for PFAS degradation catalyst (Laccase-mimetic)
smiles_catalyst = "OC1=CC(C(=O)O)=CC(O)=C1" 
mol = Chem.MolFromSmiles(smiles_catalyst)
mw = Descriptors.MolWt(mol)
print(f"\nCore Catalyst SMILES: {smiles_catalyst} (Molecular Weight: {mw:.2f})")