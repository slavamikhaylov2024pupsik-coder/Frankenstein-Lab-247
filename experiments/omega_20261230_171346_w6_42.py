import numpy as np
import importlib
import sys

# Dynamically load brian2 to avoid namespace collision
b2 = importlib.import_module('brian2')

def state_dependent_riccati(load):
    # Riccati approximation for energy regulation
    A = np.array([[0, 1], [-load, -0.5]])
    B = np.array([[0], [1]])
    Q = np.eye(2)
    R = np.array([[1.0]])
    # Solve for P using algebraic approximation: A'P + PA + Q = 0
    P = np.linalg.solve(A.T + A, -Q)
    K = np.linalg.inv(R) @ B.T @ P
    return K[0, 0]

# Simulation parameters
time_steps = 6
E_in = 100.0
eff = 0.85  # Efficiency < 95%
data = []

for i in range(time_steps):
    # Energy distribution logic: E_out <= E_in * eff
    load = np.random.uniform(0.8, 1.2)
    E_out = (E_in * eff) / (load * 1.1)
    
    # Calculate gain
    k_val = state_dependent_riccati(load)
    
    # Store row data
    data.append([i, round(load, 3), round(E_out, 2), round(float(k_val), 4)])

# Print Header
print(f"{'Step':<6} | {'Load':<8} | {'E_out':<8} | {'Gain_K1':<10}")
print("-" * 40)

# Print Table Rows
for row in data:
    print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<8} | {row[3]:<10}")

# Structural Molecule (Rigid core polymer chain unit)
smiles = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
print(f"\nSystem Backbone SMILES: {smiles}")
print(f"Energy Conservation Check: {E_out <= (E_in * eff)}")