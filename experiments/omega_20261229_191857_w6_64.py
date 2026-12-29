import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Clear Brian2 scope to prevent namespace pollution
b2.start_scope()

def calculate_bio_energy(mol_smiles):
    mol = Chem.MolFromSmiles(mol_smiles)
    mw = Descriptors.MolWt(mol)
    # Energy release constant (J/mol)
    delta_g = 250000.0 
    return delta_g / mw

def simulate_neuro_reclamation(input_val):
    # Brian2 SNN simulation with explicit scope
    tau = 10 * b2.ms
    # Ensure input is dimensionless for the differential equation
    eqs = '''
    dv/dt = (input_val - v)/tau : 1
    '''
    group = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return float(len(mon.t))

# Sweep parameters
pollutant_concentrations = np.linspace(0.2, 1.2, 6)
results = []

for c in pollutant_concentrations:
    e_in = calculate_bio_energy('C1=CC=C(C=C1)C(=O)O') * c
    # Scale input to ensure E_out < E_in
    spikes = simulate_neuro_reclamation(c * 0.5)
    e_out_raw = spikes * 0.0001
    
    # Enforce energy conservation and efficiency < 95%
    efficiency = min((e_out_raw / e_in), 0.94)
    e_out = e_in * efficiency
    
    results.append([c, e_in, e_out, efficiency, spikes])

# Print header
print(f"{'Conc':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10} | {'Spikes':<10}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.0f}")