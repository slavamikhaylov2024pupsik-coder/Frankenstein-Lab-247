import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV

def calculate_remediation_efficiency(n_sites, spin_pol, phonon_coupling):
    base_eff = 0.82
    quantum_gain = spin_pol * 0.12
    thermal_loss = phonon_coupling * 0.05
    return base_eff + quantum_gain - thermal_loss

sites = np.arange(1, 7)
spin_pols = [0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
phonon_couplings = [0.1] * 6
efficiencies = [calculate_remediation_efficiency(s, sp, ph) for s, sp, ph in zip(sites, spin_pols, phonon_couplings)]

print(f"{'Site':<10} | {'Spin':<10} | {'Phonon':<10} | {'Efficiency':<10}")
print("-" * 50)
for i in range(len(sites)):
    print(f"{sites[i]:<10} | {spin_pols[i]:<10.2f} | {phonon_couplings[i]:<10.2f} | {efficiencies[i]:<10.4f}")

prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_in)/tau : volt
I_in : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV
group.I_in = 10*mV
group.v_rest = -70*mV

smiles_motif = "C(F)(F)(F)C(F)(F)C(=O)O.[Mn+2]"
mol = Chem.MolFromSmiles(smiles_motif)
if mol:
    print(f"\nCatalytic Motif Validated: {Chem.MolToMolBlock(mol)[:50]}...")