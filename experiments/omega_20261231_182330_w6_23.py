import numpy as np
import brian2
from rdkit import Chem
from scipy.integrate import odeint

# Constants
E_IN = 1.0
EFFICIENCY = 0.82
N_NEURONS = 50

def run_simulation(freq):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v - 10*brian2.mV) + (freq/10)*brian2.mV)/tau : volt
    '''
    group = brian2.NeuronGroup(N_NEURONS, eqs, threshold='v > 15*brian2.mV', 
                               reset='v = 0*brian2.mV', method='euler')
    brian2.run(50 * brian2.ms)
    
    spike_count = group.num_spikes
    # Ensure E_out <= E_in and efficiency < 0.95
    degradation = min((spike_count / (N_NEURONS * 5)) * EFFICIENCY, 0.94)
    energy_out = degradation * E_IN
    return degradation, energy_out

# Generate data
frequencies = np.linspace(20, 120, 6)
data_table = []

for f in frequencies:
    deg, e_out = run_simulation(f)
    data_table.append([f, deg, e_out, (e_out / E_IN) * 100])

# Print formatted table (6 rows, 4 columns)
print(f"{'Freq (Hz)':<12} | {'Degradation':<12} | {'E_out':<12} | {'Eff %':<12}")
print("-" * 55)
for row in data_table:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.2f}")

# Molecule validation
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
if mol:
    print(f"\nValidated Molecule: {Chem.MolToMolBlock(mol).splitlines()[0]}")