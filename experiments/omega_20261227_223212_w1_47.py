import numpy as np
from scipy.integrate import solve_ivp

def paraconsistent_dynamics(t, y):
    ch, ca, energy = y
    k_degrad = 0.04
    k_recrystal = 0.035
    d_ch = -k_degrad * ch * energy + k_recrystal * ca * (1.0 - energy)
    d_ca = k_degrad * ch * energy - k_recrystal * ca * (1.0 - energy)
    d_energy = 0.05 * (k_degrad * ch) - 0.04 * energy
    return [d_ch, d_ca, d_energy]

y0 = [0.7, 0.3, 0.5]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(paraconsistent_dynamics, t_span, y0, t_eval=t_eval)

results = []
for i, t_val in enumerate(sol.t):
    ch_val = sol.y[0][i]
    ca_val = sol.y[1][i]
    en_val = sol.y[2][i]
    raman_shift = ch_val * 173.0 + ca_val * 183.0
    viscoelastic_modulus = ch_val * 120.0 + ca_val * 5.0
    efficiency = max(0.0, min(94.9, (1.0 - abs(ch_val - ca_val)) * 90.0))
    
    results.append({
        "Time_s": round(t_val, 2),
        "CH_Phase_A": round(ch_val, 3),
        "CA_Phase_nonA": round(ca_val, 3),
        "Degradation_Energy": round(en_val, 3),
        "Raman_A1_cm-1": round(raman_shift, 2),
        "Modulus_GPa": round(viscoelastic_modulus, 2),
        "Cycle_Efficiency_pct": round(efficiency, 2)
    })

print("--- PARACONSISTENT FUSION: MPBIA DEVICE DYNAMICS ---")
header = f"{'Time_s':<10} {'CH_Phase_A':<12} {'CA_Phase_nonA':<15} {'Degradation_Energy':<20} {'Raman_A1_cm-1':<15} {'Modulus_GPa':<15} {'Cycle_Efficiency_pct':<22}"
print(header)
print("-" * len(header))
for r in results:
    row_str = f"{r['Time_s']:<10.2f} {r['CH_Phase_A']:<12.3f} {r['CA_Phase_nonA']:<15.3f} {r['Degradation_Energy']:<20.3f} {r['Raman_A1_cm-1']:<15.2f} {r['Modulus_GPa']:<15.2f} {r['Cycle_Efficiency_pct']:<22.2f}"
    print(row_str)