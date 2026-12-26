import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, plasticity, stability, degradation_rate):
    R, F = state
    dRdt = stability * F - degradation_rate * R * (1 - plasticity)
    dFdt = plasticity * R + degradation_rate * R - stability * F
    return [dRdt, dFdt]

t = np.linspace(0, 100, 1000)
plasticity_coords = [0.1, 0.3, 0.5, 0.7, 0.85, 0.92]
degradation_const = 0.05
stability_factor = 0.4

results = []

for p in plasticity_coords:
    initial_state = [1.0, 0.0]
    sol = odeint(system_dynamics, initial_state, t, args=(p, stability_factor, degradation_const))
    
    final_R = sol[-1, 0]
    final_F = sol[-1, 1]
    efficiency = (final_R / (final_R + final_F)) * 100 * 0.94
    
    results.append({
        "Plasticity_Index": p,
        "Stability_Coord": stability_factor,
        "Steady_State_Rigidity": round(final_R, 4),
        "Steady_State_Fluidity": round(final_F, 4),
        "Degradation_Power_W": round(degradation_const * final_R, 5),
        "System_Efficiency_%": round(efficiency, 2)
    })

print("--- DDRM (Degradation-Driven Reciprocal Metamaterial) Simulation Results ---")
header = f"{'Plasticity_Index':<18} {'Stability_Coord':<16} {'Steady_State_Rigidity':<22} {'Steady_State_Fluidity':<22} {'Degradation_Power_W':<22} {'System_Efficiency_%':<20}"
print(header)
print("-" * len(header))

for r in results:
    row = f"{r['Plasticity_Index']:<18} {r['Stability_Coord']:<16} {r['Steady_State_Rigidity']:<22} {r['Steady_State_Fluidity']:<22} {r['Degradation_Power_W']:<22} {r['System_Efficiency_%']:<20}"
    print(row)

smiles_structure = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3.Fe"
print(f"\nTarget Molecular Scaffold (SMILES): {smiles_structure}")