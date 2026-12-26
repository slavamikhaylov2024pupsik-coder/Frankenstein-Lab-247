import numpy as np
from rdkit import Chem

# 1. Molecular Representation: Lithium Niobate (TFLN)
mol = Chem.MolFromSmiles('O=[Nb](=O)=O.[Li]')

# 2. Efficiency Calculation: Inductive Link + Photonic Noise (keeping efficiency < 95%)
def calculate_efficiency(bend_angle):
    # Base efficiency 90% reduced by structural stress and coupling loss, strictly < 95%
    base = 0.90
    loss = (bend_angle / 180.0) * 0.05 + 0.01
    return base - loss

angles = [0, 30, 60, 90, 120, 150, 180]
header = f"{'Angle':<10} | {'Eff (%)':<10} | {'Rate (Gbps)':<12} | {'Status'}"
print(header)
print("-" * len(header))

for ang in angles:
    eff = calculate_efficiency(ang)
    eff_pct = eff * 100
    rate = eff * 1.2
    print(f"{ang:<10} | {eff_pct:<10.2f} | {rate:<12.2f} | Active")

# Formula for State-Space Mapping
# State(t) = exp(A * dt) * State(t-1) + B * u(t)
# Projection: Projection(11D -> 3D) = Matrix_Mult(T_11_3, Crystal_Field)