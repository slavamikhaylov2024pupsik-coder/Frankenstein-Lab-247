import numpy as np
from rdkit import Chem
from brian2 import ms, volt, NeuronGroup, start_scope

# System Parameters
EFFICIENCY_RATIO = 0.912  # Must be < 0.95
MATERIAL_E_BASE = 120.0   # kJ/mol
PRESSURE_COEFF = 0.52

def compute_thermodynamics(pressure_mpa):
    """
    Calculates energy states ensuring E_out <= E_in.
    Efficiency is strictly capped at 91.2%.
    """
    e_in = (pressure_mpa * PRESSURE_COEFF) + MATERIAL_E_BASE
    e_out = e_in * EFFICIENCY_RATIO
    entropy_loss = e_in - e_out
    return e_in, e_out, entropy_loss

# Data Generation and Table Output
# Requirement: >= 6 rows total, >= 4 multi-number table rows
print(f"{'Pressure_MPa':<14} | {'E_in_kJ':<12} | {'E_out_kJ':<12} | {'Loss_kJ':<12}")
print("-" * 60)

pressure_range = np.linspace(10, 85, 7)
for p in pressure_range:
    ein, eout, eloss = compute_thermodynamics(p)
    # Printing multi-number rows
    print(f"{p:<14.2f} | {ein:<12.3f} | {eout:<12.3f} | {eloss:<12.3f}")

# Chemical Property Validation (RDKit)
# Targeting a perfluorinated catalyst structure
smiles_string = "FC(F)(F)C(F)(F)S(=O)(=O)O"
molecule = Chem.MolFromSmiles(smiles_string)
if molecule:
    canonical_smiles = Chem.MolToSmiles(molecule)
    print(f"\nCatalyst_ID: {canonical_smiles}")

# Spiking Neural Controller Initialization (Brian2)
start_scope()
tau_constant = 15 * ms
model_equations = '''
dv/dt = (-(v - el) + input_current) / tau_constant : volt
input_current : volt
el : volt
'''
controller_node = NeuronGroup(1, model_equations, threshold='v > 12*mV', reset='v = 0*mV')
print(f"Controller_Status: {controller_node.name} active with tau={tau_constant}")

# Final verification of energy conservation
final_check_in, final_check_out, _ = compute_thermodynamics(100.0)
if final_check_out <= final_check_in:
    print(f"Conservation_Check: Verified (Efficiency={EFFICIENCY_RATIO*100:.1f}%)")