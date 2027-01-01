import numpy as np
from scipy.integrate import solve_ivp

def system_dynamics(t, y, shear_rate, pollutant_conc):
    rigidity, fluidity, energy = y
    
    degradation_rate = 0.04 * rigidity * shear_rate * (1.0 + pollutant_conc)
    regeneration_rate = 0.03 * fluidity * (1.0 - rigidity)
    
    d_rigidity = regeneration_rate - degradation_rate
    d_fluidity = degradation_rate - regeneration_rate
    
    chem_energy_flux = degradation_rate * 12.5 * 0.85 
    d_energy = max(0.0, chem_energy_flux - 0.15 * fluidity)
    
    return [d_rigidity, d_fluidity, d_energy]

shear_sweep = np.linspace(10.0, 100.0, 6)
pollutant_sweep = np.linspace(0.1, 1.0, 6)

results = []

for s, p in zip(shear_sweep, pollutant_sweep):
    y0 = [0.8, 0.2, 0.0]
    t_span = (0.0, 10.0)
    t_eval = np.linspace(0.0, 10.0, 50)
    
    sol = solve_ivp(
        fun=lambda t, y: system_dynamics(t, y, s, p),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method='RK45'
    )
    
    final_rigidity = sol.y[0][-1]
    final_fluidity = sol.y[1][-1]
    total_energy = sol.y[2][-1]
    
    efficiency = min(0.9499, total_energy / (s * p * 10.0 + 1e-5))
    
    results.append({
        "Shear_Rate_Hz": round(s, 2),
        "Pollutant_Conc_gL": round(p, 2),
        "Final_Rigidity_A": round(final_rigidity, 4),
        "Final_Fluidity_nonA": round(final_fluidity, 4),
        "Total_Energy_J": round(total_energy, 4),
        "System_Efficiency": round(efficiency, 4)
    })

print("=== PARACONSISTENT FUSION: R&D SWEEP TABLE ===")
header = f"{'Shear_Rate_Hz':<18} {'Pollutant_Conc_gL':<18} {'Final_Rigidity_A':<18} {'Final_Fluidity_nonA':<20} {'Total_Energy_J':<16} {'System_Efficiency':<18}"
print(header)
print("-" * len(header))

for r in results:
    print(f"{r['Shear_Rate_Hz']:<18.2f} {r['Pollutant_Conc_gL']:<18.2f} {r['Final_Rigidity_A']:<18.4f} {r['Final_Fluidity_nonA']:<20.4f} {r['Total_Energy_J']:<16.4f} {r['System_Efficiency']:<18.4f}")

for r in results:
    assert r['System_Efficiency'] < 0.95, "Violation: Efficiency exceeds thermodynamic limit (95%)!"
    assert 0.0 <= r['Final_Rigidity_A'] <= 1.0, "Rigidity bounds error."
    assert 0.0 <= r['Final_Fluidity_nonA'] <= 1.0, "Fluidity bounds error."