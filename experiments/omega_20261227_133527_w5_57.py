import numpy as np
from brian2 import ms, volt, mV

# Simulation parameters
N = 100
taum = 20 * ms
v_rest = -70 * mV

# Physics efficiency calculation
def calculate_efficiency(friction_loss, heat_loss, control_latency):
    # Total Efficiency = 1 - (Energy loss / Total input)
    total_loss = friction_loss + heat_loss + (control_latency * 0.001)
    return (1.0 - total_loss) * 100

# Generate data without pandas
header = f"{'Iteration':<10} | {'Friction':<10} | {'Heat':<10} | {'Latency':<10} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    f = 0.02 + (i * 0.01)
    h = 0.01 + (i * 0.005)
    l = 10 + i
    eff = calculate_efficiency(f, h, l)
    status = "STABLE" if eff < 95 else "UNSTABLE"
    print(f"{i+1:<10} | {f:<10.2f} | {h:<10.3f} | {l:<10} | {eff:<12.2f} | {status:<10}")

# SMILES for bio-compatible sensor polymer
smiles_polymer = "CC(C(=O)O)OC(=O)C"
print(f"\nTarget Molecule SMILES: {smiles_polymer}")