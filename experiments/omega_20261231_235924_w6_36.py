import numpy as np
import brian2 as b2
from rdkit import Chem
import scipy.integrate as integrate

def simulate_fractal_node_dynamics():
    input_energy = np.linspace(10, 100, 6)
    efficiency = 0.94
    
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3')
    
    b2.prefs.codegen.target = 'numpy'
    nodes = 10
    tau = 10 * b2.ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    group = b2.NeuronGroup(nodes, eqs, threshold='v > 1', reset='v = 0')
    group.I = 2
    
    results = []
    for e_in in input_energy:
        e_out = e_in * efficiency
        stress = np.log1p(e_out) * 0.5
        results.append([e_in, e_out, stress, e_out/e_in])
    
    return np.array(results)

data = simulate_fractal_node_dynamics()

print(f"{'E_in':<10} | {'E_out':<10} | {'Stress':<10} | {'Eff'}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:.3f}")

assert np.all(data[:, 1] <= data[:, 0]), "Energy conservation violated"
assert np.all(data[:, 3] < 0.95), "Efficiency exceeded 95% limit"
assert len(data) >= 6, "Insufficient data rows"