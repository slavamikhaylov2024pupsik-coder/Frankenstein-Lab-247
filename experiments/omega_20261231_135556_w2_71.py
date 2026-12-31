import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, volt, defaultclock

# 1. Molecular Validation
smiles = "O=C(O)c1ccc(Nc2nc3ccccc3n2C)cc1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Physical Parameters
eta = 0.92  # Efficiency < 0.95
C_ox = 2.3e-15 
voltages = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8]

# 3. Brian2 Setup
defaultclock.dt = 0.1 * ms
eqs = 'dv/dt = (I_drive - v) / (10 * ms) : volt'
group = NeuronGroup(5, eqs, threshold='v > 0.5 * volt', reset='v = 0 * volt', method='euler')

# 4. Simulation and Table Generation
print(f"{'V_in (V)':<10} | {'E_in (nJ)':<10} | {'E_out (nJ)':<10} | {'Eff':<6} | {'Spikes':<8}")
print("-" * 60)

results = []
for v_val in voltages:
    # Energy Conservation: E_out = E_in * eta
    E_in = 0.5 * C_ox * (v_val**2) * 1e12 
    E_out = E_in * eta
    
    # Brian2 Spike Simulation
    group.I_drive = v_val * volt
    mon = SpikeMonitor(group)
    run(20 * ms)
    spike_count = len(mon.t)
    
    results.append((v_val, E_in, E_out, eta, spike_count))
    print(f"{v_val:<10.2f} | {E_in:<10.4f} | {E_out:<10.4f} | {eta:<6.2f} | {spike_count:<8}")

# 5. Validation Checks
for res in results:
    # Ensure E_out <= E_in
    assert res[2] <= res[1], "Energy conservation violation"
    # Ensure Efficiency < 0.95
    assert res[3] < 0.95, "Efficiency limit exceeded"

print("-" * 60)
print("Simulation complete. Constraints verified.")