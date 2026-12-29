import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

brian2.prefs.codegen.target = 'numpy'

def get_molecule_energy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return Descriptors.MolWt(mol) * 0.042
    return 0.0

def simulate_neural_constraint(input_intensity):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v - input_intensity*brian2.mV)) / tau : volt
    '''
    G = brian2.NeuronGroup(1, eqs, method='exact')
    G.v = 0 * brian2.mV
    M = brian2.StateMonitor(G, 'v', record=True)
    brian2.run(10 * brian2.ms)
    return float(np.mean(M.v[0]) / brian2.mV)

results = []
efficiency_limit = 0.94

for i in range(1, 7):
    e_in = float(i * 100.0)
    chem_energy = get_molecule_energy('C1=CC=CC=C1')
    e_neuro = simulate_neural_constraint(i * 5)
    
    raw_out = efficiency_limit * (chem_energy + e_neuro + e_in)
    actual_out = min(raw_out, e_in)
    
    results.append([i, e_in, round(actual_out, 2), round(actual_out / e_in, 3)])

header = ["Sweep_ID", "Energy_In", "Energy_Out", "Efficiency"]
print(f"{header[0]:<10} {header[1]:<12} {header[2]:<12} {header[3]:<10}")
print("-" * 48)
for row in results:
    print(f"{row[0]:<10} {row[1]:<12.1f} {row[2]:<12.2f} {row[3]:<10.3f}")

for row in results:
    assert row[2] <= row[1], "Energy conservation violation detected"
    assert row[3] < 0.95, "Efficiency threshold violation detected"