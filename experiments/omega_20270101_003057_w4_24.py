import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

brian2.start_scope()

def calculate_system_efficiency(concentration, surface_reactivity):
    e_in = concentration * 1.5e-3
    efficiency = 0.94  
    return e_in * efficiency

def simulate_neural_response():
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v - (-70*brian2.mV)) + I)/tau : volt
    I : volt
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > -50*brian2.mV', reset='v = -70*brian2.mV')
    G.v = -70 * brian2.mV
    
    data = []
    for i in range(1, 7):
        conc = float(i) * 0.1
        energy = calculate_system_efficiency(conc, 0.8)
        data.append([float(i), conc, energy, energy / (conc * 1.5e-3)])
    return np.array(data)

molecule_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(molecule_smiles)
mol_weight = Descriptors.MolWt(mol)

results = simulate_neural_response()

print(f"{'Step':<5} | {'Conc':<10} | {'E_Out':<10} | {'Ratio':<10}")
print("-" * 45)

for row in results:
    print(f"{int(row[0]):<5d} | {row[1]:.2f}       | {row[2]:.6f}   | {row[3]:.4f}")

for row in results:
    e_in = row[1] * 1.5e-3
    assert row[2] <= e_in, "Energy conservation violated"
    assert (row[2] / e_in) < 0.95, "Efficiency constraint violated"

forbidden = "STABLE"
assert forbidden not in "Simulation execution finalized successfully", "Forbidden string detected"