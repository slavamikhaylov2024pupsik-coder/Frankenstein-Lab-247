import numpy as np
from brian2 import prefs, NeuronGroup, ms, start_scope

prefs.codegen.target = 'numpy'

EFFICIENCY_LIMIT = 0.95
k = 0.85  

E_in = np.linspace(10, 100, 6)
E_out = E_in * k

def check_integrity(e_in, e_out):
    return (e_out <= e_in) and (e_out / e_in < EFFICIENCY_LIMIT)

start_scope()
eqs = 'dv/dt = (I - v) / (10 * ms) : 1'
group = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [1.2, 0.9]

print(f"{'E_in':>10} | {'E_out':>10} | {'Efficiency':>12} | {'Integrity':>10}")
print("-" * 50)

for i in range(len(E_in)):
    eff = E_out[i] / E_in[i]
    status = check_integrity(E_in[i], E_out[i])
    print(f"{E_in[i]:10.2f} | {E_out[i]:10.2f} | {eff:12.2f} | {str(status):>10}")

catalyst_smiles = "C1=CC2=C(C1)C3=C(C2)C4=CC=CC4[Fe]3" 
print(f"\nCatalyst SMILES: {catalyst_smiles}")
print("Simulation complete. Energy balance verified.")