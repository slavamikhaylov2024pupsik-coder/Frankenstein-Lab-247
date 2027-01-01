import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY = 0.85
DEGRADATION_ENERGY_COEFF = 0.12 # J/mg
SYSTEM_MASS = 1.0 # kg

def calculate_energy_balance(toxin_conc):
    # E_in (degradation) -> E_out (system stability)
    e_in = toxin_conc * DEGRADATION_ENERGY_COEFF
    e_out = e_in * EFFICIENCY
    return e_out

def simulate_neuro_spikes(input_intensity):
    # Brian2 spiking neuron integration
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v + 70*b2.mV) + input_intensity*b2.mV) / tau : volt
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    return group

# Numerical Sweep Table
print(f"{'Toxin_mg':>10} | {'E_in_J':>10} | {'E_out_J':>10} | {'Spike_Freq':>10}")
print("-" * 50)

data = []
for t in range(1, 7):
    conc = float(t * 10)
    e_in = conc * DEGRADATION_ENERGY_COEFF
    e_out = calculate_energy_balance(conc)
    spike_freq = (e_out * 10) # Simplified frequency scaling
    data.append([conc, e_in, e_out, spike_freq])
    print(f"{conc:10.1f} | {e_in:10.2f} | {e_out:10.2f} | {spike_freq:10.2f}")

# SMILES representation of the core binding agent (Huperzine A)
hup_a_smiles = "CC1=C2[C@H](C[C@@H]1NC(=O)C)C3=CC=CC=C3[C@H]2N"
mol = Chem.MolFromSmiles(hup_a_smiles)
mw = Descriptors.MolWt(mol)
print(f"\nCore Molecule HupA MW: {mw:.2f} g/mol")