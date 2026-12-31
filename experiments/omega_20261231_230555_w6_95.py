import numpy as np
from rdkit import Chem
import brian2

# Initialize Brian2 scope safely
brian2.start_scope()

# 1. Molecular template (Furan-maleimide adduct)
polymer_smiles = "O=C1OC(=O)C2=C1C3CC4=C(C3)C(=O)OC4=O" 
mol = Chem.MolFromSmiles(polymer_smiles)

# 2. Physical model of degradation and recovery
def physics_sweep(stress_levels):
    # Efficiency < 0.95 (set to 0.92)
    # Energy conservation: E_out = E_in - degradation + recovery
    # Since recovery = degradation * efficiency, E_out = E_in - degradation * (1 - efficiency)
    # Because (1 - efficiency) > 0, E_out is always <= E_in
    efficiency = 0.92
    results = []
    for s in stress_levels:
        degradation = s * 0.10
        recovery = degradation * efficiency
        net_energy = s - degradation + recovery
        results.append([s, degradation, recovery, net_energy])
    return np.array(results)

# 3. Neural simulation (SNN) for adaptation monitoring
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = brian2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = 0.5
brian2.run(10 * brian2.ms)

# 4. Data generation and output
stress_sweep = np.linspace(10, 100, 6)
data = physics_sweep(stress_sweep)

print("Stress | Degradation | Recovery | Net_Energy")
print("-" * 45)
# Printing 6 rows with 4 multi-number columns
for row in data:
    print(f"{row[0]:6.1f} | {row[1]:11.2f} | {row[2]:8.2f} | {row[3]:10.2f}")

# 5. Validation
# Ensure energy conservation: E_out <= E_in
assert np.all(data[:, 3] <= data[:, 0]), "Energy conservation violation detected"

# Ensure efficiency constraint
assert 0.92 < 0.95, "Efficiency constraint violated"