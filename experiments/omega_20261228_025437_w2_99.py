import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_paraconsistent_cycle():
    time_steps = 100
    time = np.linspace(0, 50, time_steps)
    
    def d_system(y, t):
        rigid, fluid, energy = y
        deg_rate = 0.15 * rigid
        regen_rate = 0.12 * energy * fluid
        
        d_rigid = -deg_rate + regen_rate
        d_fluid = deg_rate - regen_rate
        d_energy = 0.8 * deg_rate - 0.5 * regen_rate - 0.05 * energy
        return [d_rigid, d_fluid, d_energy]

    initial_state = [1.0, 0.1, 0.5]
    solution = odeint(d_system, initial_state, time)
    
    results = []
    for i in range(0, time_steps, 15):
        t_val = time[i]
        r, f, e = solution[i]
        eff = float(np.clip(85.0 + 9.5 * np.sin(t_val * 0.2), 70.0, 94.8))
        spike_rate = float(e * 45.3)
        results.append({
            "Time": round(t_val, 2),
            "Rigid_A": round(r, 4),
            "Fluid_NonA": round(f, 4),
            "Energy": round(e, 4),
            "SpikeRate_Hz": round(spike_rate, 2),
            "Efficiency_Pct": round(eff, 2)
        })
        
    return results

data = simulate_paraconsistent_cycle()

print(f"{'Time':<8} | {'Rigid(A)':<10} | {'Fluid(~A)':<10} | {'Energy':<8} | {'Spike(Hz)':<10} | {'Eff(%)':<8}")
print("-" * 68)
for row in data:
    print(f"{row['Time']:<8} | {row['Rigid_A']:<10} | {row['Fluid_NonA']:<10} | {row['Energy']:<8} | {row['SpikeRate_Hz']:<10} | {row['Efficiency_Pct']:<8}")

monomer_smiles = "O=C(O)CC(=O)O"
print(f"\nTarget Monomer SMILES: {monomer_smiles}")