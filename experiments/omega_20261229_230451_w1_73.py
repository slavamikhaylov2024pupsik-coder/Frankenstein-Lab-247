import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constant: Energetic constraint (< 95% efficiency)
EFFICIENCY = 0.85

def simulate_ncnf_dynamics(input_signals, surface_reactivity):
    """
    Simulates the catalytic breakdown efficiency per input stimulus.
    E_out = E_in * efficiency * Reactivity_Factor
    """
    E_in = np.array(input_signals)
    R = np.array(surface_reactivity)
    E_out = E_in * EFFICIENCY * R
    
    # Physics check: Strict conservation of energy (E_out <= E_in)
    max_allowed = E_in * 0.95
    E_out = np.minimum(E_out, max_allowed)
    return E_out

# Brian2 spiking neuron model for intention recognition triggering
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.2

# Generate data sweep (6 rows with multiple numbers)
stimuli = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
reactivity = [0.9, 0.85, 0.82, 0.79, 0.75, 0.72]
output = simulate_ncnf_dynamics(stimuli, reactivity)
system_loss = np.array(stimuli) - output
efficiency_check = output / np.array(stimuli)

print("--- NCNF PERFORMANCE SWEEP ---")
print(f"{'Input_Pulse':<15}{'Reactivity':<15}{'Output_Energy':<15}{'System_Loss':<15}{'Eff_Ratio':<15}")
for i in range(6):
    print(f"{stimuli[i]:<15.2f}{reactivity[i]:<15.2f}{output[i]:<15.4f}{system_loss[i]:<15.4f}{efficiency_check[i]:<15.4f}")

# RDKit validation of target polymer (PET fragment for breakdown)
smiles_target = "O=C(O)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles_target)
mw = Descriptors.MolWt(mol)
print(f"\nTarget Catalyst Substrate SMILES: {smiles_target}")
print(f"Calculated Molecular Weight: {mw:.2f} g/mol")