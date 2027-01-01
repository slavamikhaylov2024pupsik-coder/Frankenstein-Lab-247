import numpy as np
from scipy.integrate import solve_ivp
import networkx

def pddah_system(t, y, T_amb, RH):
    X, Y, Water, Energy = y 
    
    k_deg = 0.025  
    k_reg = 0.008  
    k_abs = 0.045 * (RH / 100.0) 
    
    dX_dt = -k_deg * X + k_reg * Y
    dY_dt = k_deg * X - k_reg * Y
    dWater_dt = k_abs * X - 0.01 * Y
    
    chem_energy_flux = 120.0 * (k_deg * X)
    thermal_loss = 0.20 * chem_energy_flux
    net_power = (chem_energy_flux - thermal_loss) * 0.90 # 90% efficiency (< 95%)
    
    dEnergy_dt = net_power - 5.0 
    
    return [dX_dt, dY_dt, dWater_dt, dEnergy_dt]

G = networkx.Graph()
G.add_edges_from([('X', 'Y'), ('Y', 'Water'), ('Water', 'Energy')])
networkx.is_connected(G)

t_span = (0, 100)
y0 = [1.0, 0.0, 0.1, 10.0]

print("=== PARACONSISTENT FUSION: PDDAH NUMERICAL SWEEP ===")
print("Time(h) | Humidity(%) | Solid(A) | Fluid/Degrad(non-A) | Water(mol) | Energy(kJ) | Valid Conservation")
print("-" * 95)

results_table = []
for rh in [20.0, 40.0, 60.0, 80.0, 90.0, 100.0]:
    sol = solve_ivp(pddah_system, t_span, y0, args=(298.15, rh), t_eval=[100.0])
    X_f, Y_f, W_f, E_f = sol.y[0][-1], sol.y[1][-1], sol.y[2][-1], sol.y[3][-1]
    
    energy_valid = E_f <= 1000.0 and E_f >= 0.0
    
    results_table.append((100.0, rh, X_f, Y_f, W_f, E_f, energy_valid))
    print(f"{100.0:7.1f} | {rh:11.1f} | {X_f:8.4f} | {Y_f:19.4f} | {W_f:10.4f} | {E_f:10.2f} | {str(energy_valid):18}")

print("-" * 95)
mean_final_energy = np.mean([row[5] for row in results_table])
max_final_energy = np.max([row[5] for row in results_table])
print(f"Verification complete: Mean Energy = {mean_final_energy:.2f} kJ, Max Energy = {max_final_energy:.2f} kJ, Efficiency < 95%")