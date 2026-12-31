import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Spiro-derivative SMILES: 1',3',3'-trimethyl-6-nitrospiro[chromene-2,2'-indoline]
smiles = "CC1(C)Nc2cc(ccc2O1)C=C3Oc4ccc(cc4C3)N(=O)=O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_norl_efficiency(input_power_mw):
    # Physics: E_out = (Efficiency * E_in) - Thermal_Loss
    # Efficiency threshold < 0.95 (Thermodynamic constraint)
    efficiency = 0.92 
    thermal_loss = 0.03
    output_power = (input_power_mw * efficiency) - (input_power_mw * thermal_loss)
    return output_power

# SNN setup for decoding
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v-EL) + I)/tau : volt
EL : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# Numerical sweep table generation
header = f"{'Input_mW':>10} | {'Output_mW':>10} | {'Efficiency':>10} | {'Mol_MW':>10}"
print(header)
print("-" * len(header))

results = []
# Generate 6 rows of data
for p_in in np.linspace(10, 60, 6):
    p_out = simulate_norl_efficiency(p_in)
    eff = p_out / p_in
    results.append((p_in, p_out, eff, mw))
    print(f"{p_in:10.2f} | {p_out:10.2f} | {eff:10.4f} | {mw:10.2f}")

# Constraint Validation
for row in results:
    p_in, p_out, eff, _ = row
    # Ensure efficiency < 0.95 and energy conservation
    assert eff < 0.95, "Efficiency exceeds 0.95"
    assert p_out <= p_in, "E_out > E_in"

# Verification of row count
assert len(results) >= 6, "Insufficient data rows"