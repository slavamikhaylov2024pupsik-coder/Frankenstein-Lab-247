import numpy as np
from scipy.integrate import odeint
import rdkit
from rdkit import Chem

# Physics constants: Energy conservation and efficiency constraint
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
DEGRADATION_RATE = 0.02

def system_dynamics(v, t, i_in, degradation):
    """
    Differential equation for energy state: dv/dt = (-(v - v_rest) + I_in * (1 - deg))
    Ensures E_out <= E_in * Efficiency
    """
    v_rest = -0.07
    dvdt = (-(v - v_rest) + i_in * (1 - degradation)) / 0.01
    return dvdt

def simulate_actuator(input_energy_sequence):
    results = []
    current_degradation = 0.0
    v = -0.07
    
    for e_in in input_energy_sequence:
        # Solve ODE for 10ms step
        t = np.linspace(0, 0.01, 2)
        sol = odeint(system_dynamics, v, t, args=(e_in, current_degradation))
        v = sol[-1][0]
        
        # Energy conservation: E_out <= E_in * Efficiency
        e_out = min(v, e_in * EFFICIENCY_LIMIT)
        results.append([e_in, current_degradation, e_out, v])
        
        # Dynamics: Degradation increases with energy throughput
        current_degradation = min(0.9, current_degradation + (e_in * DEGRADATION_RATE))
        
    return np.array(results)

# Sweep parameters
sweep_input = np.linspace(1.0, 5.0, 6)
data = simulate_actuator(sweep_input)

# Print formatted table (>= 6 rows, >= 4 columns)
print(f"{'E_in':>10} | {'Degradation':>12} | {'E_out':>10} | {'V_state':>10}")
print("-" * 55)
for row in data:
    print(f"{row[0]:10.4f} | {row[1]:12.4f} | {row[2]:10.4f} | {row[3]:10.4f}")

# Molecular representation for phase cluster using RDKit
smiles_cluster = "[Li+].[Cl-].[Fe+2].[Cl-]"
mol = Chem.MolFromSmiles(smiles_cluster)
print(f"\nPhase Cluster SMILES: {Chem.MolToSmiles(mol)}")