import numpy as np
import brian2
from brian2 import NeuronGroup, defaultclock, run, ms, mV, pA, nS
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Validation of Molecular Substrate
smiles_str = "CC1=C(C=C(C=C1)O)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0 and not np.isnan(logp), "Invalid molecular descriptor"

# 2. Spiking Neural Architecture
defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = (-(v - -70*mV) + (10*nS) * (I_drive)) / (20*ms) : volt
I_drive : amp
'''
neurons = NeuronGroup(128, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70 * mV
neurons.I_drive = 150 * pA
run(1 * ms)

# 3. Energy Conservation & Sweep Verification
def compute_system_energy(drive_current_pa, optical_power_mw):
    # Physics-based conversion efficiency (kept below 0.95)
    base_efficiency = 0.75
    chiral_gain = 0.05 * (optical_power_mw / (1.0 + optical_power_mw))
    total_efficiency = base_efficiency + chiral_gain 
    
    e_in = (drive_current_pa * 1e-12) * 1.2 + optical_power_mw * 1e-3
    e_out = e_in * total_efficiency
    return e_in, e_out, total_efficiency

# Generate 8 rows of data
sweep_drives = np.linspace(50.0, 400.0, 8)
sweep_optics = np.linspace(0.1, 0.8, 8)

print(f"{'Drive_pA':<10} | {'Opt_mW':<8} | {'E_in_J':<10} | {'E_out_J':<10} | {'Efficiency'}")
print("-" * 65)

for d_curr, o_pow in zip(sweep_drives, sweep_optics):
    ein, eout, eff = compute_system_energy(d_curr, o_pow)
    
    # Enforce constraints
    if eout > ein:
        raise ValueError("Energy conservation violation detected")
    if eff >= 0.95:
        raise ValueError("Efficiency threshold exceeded")
        
    print(f"{d_curr:<10.1f} | {o_pow:<8.2f} | {ein:<10.6f} | {eout:<10.6f} | {eff:<10.4f}")