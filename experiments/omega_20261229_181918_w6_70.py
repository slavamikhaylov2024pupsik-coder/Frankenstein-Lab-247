import numpy as np
import brian2
from rdkit import Chem
from scipy.integrate import odeint

mol = Chem.MolFromSmiles('CN1C2CCC1C3C(C2=O)=C(C4=CC=CC=C4N3)C5=C(C=CC(=C5)OC)')

brian2.start_scope()
tau = 20 * brian2.ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : 1
Vr : 1
I : 1
'''
G = brian2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.Vr = 'rand()*0.5'

def metabolic_response(e_in):
    efficiency = 0.92
    return (e_in * 0.1) * efficiency

I_sweep = np.linspace(0.5, 2.0, 6)
results = []

for i_val in I_sweep:
    G.I = i_val
    brian2.run(10 * brian2.ms)
    e_out = metabolic_response(i_val)
    results.append([i_val, np.mean(G.v), e_out, i_val * 0.1])

print(f"{'Input_Haptic':<15} | {'Avg_Potential':<15} | {'Metabolite_E':<15} | {'Max_Potential_E':<15}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<15.3f} | {row[1]:<15.3f} | {row[2]:<15.4f} | {row[3]:<15.4f}")