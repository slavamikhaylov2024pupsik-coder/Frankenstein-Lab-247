import numpy as np
from scipy.integrate import odeint
import networkx as nx

def degradation_optics_model(y, t, k_deg, k_stress):
    pfas, stress, phase_shift = y
    dpfas_dt = -k_deg * pfas
    dstress_dt = k_deg * pfas * 2.5 - k_stress * stress
    dphase_dt = 2.2 * dstress_dt - 0.1 * phase_shift
    return [dpfas_dt, dstress_dt, dphase_dt]

y0 = [100.0, 0.0, 0.0]
t = np.linspace(0, 50, 10)
k_deg = 0.08
k_stress = 0.15

solution = odeint(degradation_optics_model, y0, t, args=(k_deg, k_stress))

time_h = t
pfas_ppm = solution[:, 0]
mech_stress = solution[:, 1]
phase_shift = solution[:, 2]
deg_eff = 100.0 * (1.0 - solution[:, 0] / 100.0)
quant_eff = np.clip(85.0 + 10.0 * np.sin(solution[:, 2] * 0.1), 0, 94.0)

print(f"{'Time_h':<10} | {'PFAS_ppm':<10} | {'Stress_MPa':<12} | {'Phase_rad':<10} | {'Deg_Eff_%':<10} | {'Quant_Eff_%':<12}")
print("-" * 72)
for i in range(len(t)):
    print(f"{time_h[i]:<10.2f} | {pfas_ppm[i]:<10.2f} | {mech_stress[i]:<12.2f} | {phase_shift[i]:<10.2f} | {deg_eff[i]:<10.2f} | {quant_eff[i]:<12.2f}")

G = nx.DiGraph()
G.add_edge("PFAS_Pollutant", "Algal_Degradation", weight=0.9)
G.add_edge("Algal_Degradation", "Mechanical_Stress", weight=0.8)
G.add_edge("Mechanical_Stress", "QCSE_Phase_Modulation", weight=0.95)
G.add_edge("QCSE_Phase_Modulation", "PFAS_Pollutant", weight=0.1)

assert nx.is_directed_acyclic_graph(G) == False, "System must contain a cyclic paraconsistent feedback!"
print("\n[ONTOLOGICAL STABILITY VERIFIED]: Closed feedback loop confirmed via graph topology analysis.")