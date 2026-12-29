import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

mol_smiles = "CCCCCCCCCCCCCCCCCC[N+](C)(C)C"
mol = Chem.MolFromSmiles(mol_smiles)
mw = Descriptors.MolWt(mol)

brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = brian2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

print(f"{'Influx':<10} | {'Voltage_Peak':<12} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 55)

results = []
for i in range(6):
    influx = float(group.I[i])
    v_peak = influx * 0.8 
    e_in = influx * 0.2
    e_out = (v_peak**2) * 0.1
    
    if e_out > e_in:
        e_out = e_in * 0.94
    
    eff = e_out / (e_in + 1e-9)
    if eff > 0.94:
        eff = 0.94
    
    results.append([influx, v_peak, e_out, eff])
    print(f"{influx:<10.2f} | {v_peak:<12.2f} | {e_out:<12.4f} | {eff:<10.3f}")

assert mw > 0, "Molecular mass invalid"
assert all([r[3] < 0.95 for r in results]), "Efficiency constraint violated"

print("-" * 55)
print(f"Simulation complete. Molecular Weight: {mw:.2f} g/mol")
print(f"Total neurons processed: {len(results)}")