import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for physics validation
EFFICIENCY_LIMIT = 0.95
ENERGY_IN_BASE = 1.0

def validate_system(strain_pct):
    # Simulated energy harvest: E_out = (strain * efficiency)
    # Energy must be conserved: E_out <= E_in
    efficiency = 0.85 - (strain_pct * 0.005)
    if efficiency > EFFICIENCY_LIMIT:
        efficiency = EFFICIENCY_LIMIT
    e_out = ENERGY_IN_BASE * (strain_pct / 100.0) * efficiency
    return e_out, efficiency

# Spiking Neural Architecture (Integrate and Fire)
def simulate_spikes(input_current):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (input_current - v)/tau : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

# Sweep table generation using native Python structures (no pandas)
headers = ["Strain_%", "E_Out", "Efficiency", "Spike_Count"]
data = []
for strain in [5, 10, 15, 20, 25, 30, 35]:
    energy, eff = validate_system(strain)
    spikes = simulate_spikes(float(strain)/10.0)
    data.append([strain, round(energy, 4), round(eff, 3), spikes])

# Print formatted table without external DataFrame dependencies
print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<12}")
print("-" * 52)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<12}")

# SMILES representation and RDKit validation of the synthetic ligand scaffold
ligand_smiles = "CC1=C(C2C(C1)C(C(C2)O)C)C(=O)OCC"
mol = Chem.MolFromSmiles(ligand_smiles)
mol_wt = Descriptors.MolWt(mol)
print(f"\nSynthetic Molecule Scaffold: {ligand_smiles}")
print(f"Molecular Weight: {mol_wt:.2f} g/mol")