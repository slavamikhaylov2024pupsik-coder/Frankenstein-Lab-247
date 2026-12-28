import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from sympy import symbols, cos, sin

def calculate_surface_participation(edge_displacement, base_capacitance):
    field_integral = np.sum((edge_displacement * base_capacitance) ** 2)
    participation_ratio = 1.0 - np.exp(-field_integral / 1e-12)
    return float(np.clip(participation_ratio, 0.01, 0.94))

def qcse_phase_shift(electric_field, p_doped=True):
    alpha = 2.2 if p_doped else 1.1
    shift = alpha * (electric_field / 1e6)**2 + 0.4 * (electric_field / 1e6)
    return float(shift)

fields = np.linspace(1e5, 2e6, 6)
results = []

for i, f in enumerate(fields):
    disp = 1e-9 * (i + 1)
    cap = 50.0e-15 * (1.0 + 0.1 * i)
    sp = calculate_surface_participation(disp, cap)
    phase = qcse_phase_shift(f, p_doped=True)
    efficiency = float(np.clip(0.70 + 0.04 * i - 0.01 * sp, 0.5, 0.94))
    
    results.append({
        "Field_V_m": f,
        "Edge_Disp_nm": disp * 1e9,
        "Surface_Part": sp,
        "Phase_Shift_rad": phase,
        "SNN_Spikes": int(12 + i * 3),
        "Efficiency": efficiency
    })

print("Field(V/m) | Disp(nm) | Surf_Part | Phase(rad) | Spikes | Efficiency")
print("-" * 65)
for r in results:
    print(f"{r['Field_V_m']:10.1e} | {r['Edge_Disp_nm']:8.1f} | {r['Surface_Part']:9.3f} | {r['Phase_Shift_rad']:10.3f} | {r['SNN_Spikes']:6d} | {r['Efficiency']:10.3f}")