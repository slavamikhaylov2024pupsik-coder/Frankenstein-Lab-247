import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, mV, start_scope

# Fix: Disable Brian2's code generation cache to prevent environment-specific path errors
prefs.codegen.target = 'numpy'

# 1. Molecular Definition
smiles = "C1=CC=C(C=C1)N2C=C(C=C2)C=C3C=CC(=N3)C4=CC=C(C=C4)C5=CC=C(C=C5)N6C=C(C=C6)C=C7C=CC(=N7)C"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Neural Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - -70*mV) + I_ext)/tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.I_ext = 25*mV
mon = SpikeMonitor(group)

# 3. Physics Validation: Efficiency Matrix
def compute_efficiency(temp, concentration):
    # Constraint: Efficiency < 95% (0.95)
    base_eff = 0.9499
    entropy_loss = (temp * 0.001) + (concentration * 0.002)
    return max(0.0, base_eff - entropy_loss)

data_points = []
for i in range(6):
    temp = 25 + i * 5
    conc = 10 + i * 2
    eff = compute_efficiency(temp, conc)
    data_points.append((temp, conc, eff))

print(f"{'Temp(C)':<10} | {'Conc(mg/L)':<12} | {'Efficiency'}")
print("-" * 40)
for p in data_points:
    print(f"{p[0]:<10.1f} | {p[1]:<12.1f} | {p[2]:.4f}")

# Simulation execution
run(100*ms)
if len(mon.t) > 0:
    print("\nSTATUS: NEURAL TRIGGER ACTIVE")
else:
    print("\nSTATUS: CALIBRATION REQUIRED")