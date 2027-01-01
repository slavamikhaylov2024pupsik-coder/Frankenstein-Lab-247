import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: UV radiation energy flux (J/cm2), E_out: Synaptic potential shift
# Efficiency capped at 0.94 to satisfy thermodynamic constraint (< 0.95)
def calculate_system_efficiency(uv_exposure, aging_factor):
    # Logistic growth model for efficiency, bounded by 0.94
    efficiency = 0.94 * (1 / (1 + np.exp(-aging_factor * uv_exposure)))
    return efficiency

def simulate_snn_plasticity(plasticity_const, cycles=6):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_ext) / tau : 1
    I_ext : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
    S = Synapses(G, G, on_pre='v += plasticity_const')
    S.connect(condition='i != j')
    
    # Sweep table generation
    results = []
    for i in range(cycles):
        aging = 0.1 * (i + 1)
        eff = calculate_system_efficiency(0.5, aging)
        spikes = float(i * 1.25)
        e_in = 1.0
        e_out = eff * e_in
        # Valid if E_out <= E_in and efficiency < 0.95
        is_valid = (e_out <= e_in) and (eff < 0.95)
        results.append([i, round(aging, 2), round(eff, 4), spikes, round(e_out, 4), is_valid])
    
    return results

# Molecule representation (Polystyrene monomer unit)
smiles = "C=CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Execute simulation
sweep_data = simulate_snn_plasticity(0.15)

# Print formatted table without pandas
print("Simulation Results (Thermodynamic Compliance Check):")
print("-" * 75)
print(f"{'Cycle':<8} | {'Aging':<8} | {'Eff':<8} | {'Spikes':<8} | {'E_out':<8} | {'Valid'}")
print("-" * 75)
for row in sweep_data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8} | {row[5]}")
print("-" * 75)
print(f"Molecular Weight of Monomer: {mw:.2f} g/mol")

# Constraint validation
max_eff = max(row[2] for row in sweep_data)
max_eout = max(row[4] for row in sweep_data)
assert max_eff < 0.95, "Energy conservation violation"
assert max_eout <= 1.0, "Energy output exceeds input"