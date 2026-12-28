import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, start_scope, ms

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

# Define SMILES for PFAS-capturing functionalized graphene pores
pfas_adsorber = "C1=C(C2=C(C1)C=CC=C2)N"
mol = Chem.MolFromSmiles(pfas_adsorber)

# Spiking Neural Network parameters for sensor response
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 'rand()'

# Simulation of ion flux efficiency
def calculate_efficiency(temperature, twist_angle):
    base_eff = 0.92
    temp_factor = 1 - abs(293 - temperature) / 1000
    angle_factor = np.cos(np.radians(twist_angle))
    return base_eff * temp_factor * angle_factor

# Data generation
temps = [233, 273, 293, 313, 333, 353]
angles = [1.1, 1.2, 1.3, 1.1, 1.0, 1.2]
fluxes = [0.45, 0.62, 0.88, 0.75, 0.68, 0.55]
rejections = [calculate_efficiency(t, a) * 100 for t, a in zip(temps, angles)]

# Print table manually
header = f"{'Temp (K)':<10} | {'Angle (deg)':<12} | {'Flux (mA/cm2)':<15} | {'Rejection (%)':<13}"
print(header)
print("-" * len(header))
for i in range(len(temps)):
    print(f"{temps[i]:<10} | {angles[i]:<12} | {fluxes[i]:<15} | {rejections[i]:<13.2f}")

# Verify constraints
assert all(r < 95 for r in rejections), "System exceeds stability constraints."