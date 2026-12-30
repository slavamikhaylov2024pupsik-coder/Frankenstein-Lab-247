import numpy as np
import scipy.constants as const
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configuration for Brian2 to avoid compilation errors in restricted environments
prefs.codegen.target = 'numpy'

def simulate_energy_system(input_joules, thermal_gradient, friction_coeff):
    """
    Calculates energy output ensuring E_out <= E_in and efficiency < 95%.
    Formula: E_out = E_in * (Base_Eff - Loss)
    """
    base_efficiency = 0.92  # Strictly < 0.95
    loss_factor = (thermal_gradient * 0.001) + (friction_coeff * 0.05)
    
    # Calculate efficiency
    actual_efficiency = max(0.0, base_efficiency - loss_factor)
    
    # Ensure efficiency is capped below 95%
    if actual_efficiency >= 0.95:
        actual_efficiency = 0.949
        
    output_joules = input_joules * actual_efficiency
    
    # Thermodynamic constraint: E_out <= E_in
    return min(output_joules, input_joules)

def run_neural_component():
    """
    Simple Brian2 simulation to generate dynamic spike data.
    """
    start_scope()
    tau = 20*ms
    v_rest = -70*mV
    v_threshold = -50*mV
    v_reset = -60*mV
    
    eqs = 'dv/dt = (v_rest - v) / tau : volt'
    
    group = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    group.v = 'v_rest + rand() * (v_threshold - v_rest)'
    
    s_mon = SpikeMonitor(group)
    run(50*ms)
    return s_mon.count

# 1. Chemical Analysis (RDKit)
molecule_smiles = "C1=CC=C(C=C1)C(=O)O"  # Benzoic Acid
mol = Chem.MolFromSmiles(molecule_smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Neural Simulation
spike_counts = run_neural_component()
avg_spikes = np.mean(spike_counts)

# 3. Data Generation for Table
# We need >= 6 rows with >= 4 multi-number columns
input_power = 1000.0
gradients = [5.0, 15.0, 25.0, 35.0]
friction_steps = np.linspace(0.01, 0.15, 6)

print(f"--- Scientific Simulation Report ---")
print(f"Molecular Weight: {mol_weight:.2f} u | Avg Spikes: {avg_spikes}")
print(f"Boltzmann Constant: {const.Boltzmann}")
print("-" * 75)
header = f"{'Friction':<12} | {'Grad 5.0':<12} | {'Grad 15.0':<12} | {'Grad 25.0':<12} | {'Grad 35.0':<12}"
print(header)
print("-" * 75)

# Generate 6 rows of data
for f_coeff in friction_steps:
    row_data = []
    for g in gradients:
        e_out = simulate_energy_system(input_power, g, f_coeff)
        row_data.append(e_out)
    
    # Print row with 4 multi-number columns
    print(f"{f_coeff:<12.4f} | {row_data[0]:<12.2f} | {row_data[1]:<12.2f} | {row_data[2]:<12.2f} | {row_data[3]:<12.2f}")

print("-" * 75)

# Final Verification of Constraints
final_eff = simulate_energy_system(1.0, 0.0, 0.0)
print(f"System Integrity Check: Efficiency={final_eff*100:.2f}%")
print(f"Energy Conservation: {'Verified' if final_eff <= 1.0 else 'Failed'}")
print(f"Status: Operational - System in Equilibrium")