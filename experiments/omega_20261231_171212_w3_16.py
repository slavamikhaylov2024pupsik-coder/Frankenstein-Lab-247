import numpy as np
from rdkit import Chem
from brian2 import *

# Constants for Energy Balance
EFFICIENCY_LIMIT = 0.95
E_INPUT_SCALER = 10.0 # Arbitrary units of light energy

def simulate_metabolic_net(pfoa_conc):
    # Brian2: Spiking neuron model representing metabolic state
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    # Input current proportional to toxin concentration
    I_in = pfoa_conc * 0.1 * volt
    neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    neuron.I_ext = I_in
    
    # Run simulation
    run(100*ms)
    return neuron.v[0]

def calculate_efficiency(c_in, c_out, e_in):
    # E_out <= E_in * Efficiency
    # Energy recovered from bond breakage
    energy_out = (c_in - c_out) * 5.2 
    return min(energy_out / e_in, EFFICIENCY_LIMIT)

# Sweep Table
print("C_in(mM) | E_in(J) | E_out(J) | Spikes | Efficiency | Status")
print("-" * 60)

for c in np.linspace(1.0, 6.0, 6):
    e_in = E_INPUT_SCALER * c
    c_out = c * 0.2  # 80% degradation
    eff = calculate_efficiency(c, c_out, e_in)
    spikes = simulate_metabolic_net(c)
    
    status = "STABLE" if eff < EFFICIENCY_LIMIT else "CRITICAL"
    print(f"{c:8.2f} | {e_in:7.2f} | {c_out*5.2:7.2f} | {spikes:6.2f} | {eff:10.4f} | {status}")

# Molecular scaffold representation
mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O') # PFOA
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")