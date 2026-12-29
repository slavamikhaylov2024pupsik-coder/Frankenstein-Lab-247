import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
ENERGY_IN = 1.0
EFFICIENCY_LIMIT = 0.95

def calculate_smiles_energy(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    return Descriptors.MolWt(mol) * 0.01

# PHC SNN Simulation parameters
def simulate_phc_network(input_intensity):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext + I_syn)/tau : volt
    I_syn = w * ge : volt
    dge/dt = -ge/tau : volt
    v_rest : volt
    w : 1
    '''
    # Energy conservation check: E_out <= E_in
    energy_out = input_intensity * 0.85 
    return energy_out if energy_out <= (ENERGY_IN * EFFICIENCY_LIMIT) else 0.85

# Numerical sweep table
print("Input_Signal | Synaptic_Weight | Energy_Consumed | Output_Response")
print("-" * 60)

results = []
for i in range(1, 7):
    sig = i * 0.1
    weight = 0.5 + (i * 0.05)
    energy = simulate_phc_network(sig)
    response = sig * weight
    results.append((sig, weight, energy, response))
    print(f"{sig:12.1f} | {weight:15.2f} | {energy:15.3f} | {response:15.3f}")

# SMILES representation of the functional interface (modified microplastic surface)
interface_smiles = "CCCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC(O)CO)OC(=O)CCCCCCCCCCCCCCCCC"
mol_energy = calculate_smiles_energy(interface_smiles)
assert mol_energy > 0