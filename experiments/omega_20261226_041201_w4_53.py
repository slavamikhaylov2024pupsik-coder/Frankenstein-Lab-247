import numpy as np
from scipy.integrate import odeint

# Model parameters: Degradation vs Rigidity Cycle
time_steps = 100
degradation_rate = 0.02
base_efficiency = 0.94

def system_dynamics(y, t):
    stability, chem_pot = y
    d_stability = -0.02 * stability + 0.05 * chem_pot
    d_chem_pot = -degradation_rate
    return [d_stability, d_chem_pot]

def simulate_system():
    header = ["Time", "Stability", "Chem_Pot", "Efficiency", "Delay_ms", "Phase"]
    results = [header]
    
    t_span = np.linspace(0, time_steps, time_steps)
    y0 = [1.0, 1.0]
    sol = odeint(system_dynamics, y0, t_span)
    
    for t in range(0, time_steps, 20):
        stability = sol[t, 0]
        chemical_pot = sol[t, 1]
        efficiency = base_efficiency - (0.005 * t / 100)
        
        results.append([
            t,
            round(stability, 4),
            round(chemical_pot, 4),
            round(efficiency, 4),
            round(2.5 + (1-stability)*10, 2),
            "Fusion" if stability > 0.5 else "Degrade"
        ])
            
    return results

data = simulate_system()

for row in data:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<10} | {str(row[3]):<10} | {str(row[4]):<10} | {row[5]}")

smiles_key = "CC1=C(C=C(C=C1)C)C2=CC(=O)OC2"
print(f"\nActive Molecule SMILES: {smiles_key}")