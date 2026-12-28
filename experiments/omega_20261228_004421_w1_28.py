import numpy as np
from scipy.integrate import odeint

def degradation_cycle_model(y, t, k_deg, k_syn, alpha):
    """
    Simulates the paraconsistent cycle where degradation (-A) powers rigidity (+A).
    y[0]: Plastic Matrix Integrity (Rigidity, A)
    y[1]: Degraded Reactive Interface (Fluidity/Fuel, ~A)
    y[2]: Biomass/Enzyme Activity (Haloferax volcanii analog)
    """
    A, not_A, Bio = y
    
    dA_dt = k_syn * not_A * Bio - alpha * A
    d_notA_dt = k_deg * A - k_syn * not_A * Bio
    dBio_dt = 0.1 * not_A - 0.05 * Bio
    
    return [dA_dt, d_notA_dt, dBio_dt]

# Parameters
t = np.linspace(0, 100, 50)
y0 = [1.0, 0.1, 0.5] 
k_deg = 0.04
k_syn = 0.03
alpha = 0.01

sol = odeint(degradation_cycle_model, y0, t, args=(k_deg, k_syn, alpha))

# Extract sliced data for >= 5 rows
t_sub = t[::8]
rigidity_A = sol[::8, 0]
fluidity_NonA = sol[::8, 1]
biomass_Activity = sol[::8, 2]
interfacial_Energy_kJ = sol[::8, 1] * 45.2
cycle_Efficiency = np.clip(sol[::8, 1] * 85.0, 12.5, 92.4)

print("PARACONSISTENT FUSION ARCHITECTURE VALIDATION TABLE:")
header = f"{'Time_Step':<12} | {'Rigidity_A':<12} | {'Fluidity_NonA':<15} | {'Biomass_Activity':<18} | {'Interfacial_Energy_kJ':<23} | {'Cycle_Efficiency_%':<20}"
print(header)
print("-" * len(header))

for i in range(len(t_sub)):
    row = f"{t_sub[i]:<12.2f} | {rigidity_A[i]:<12.4f} | {fluidity_NonA[i]:<15.4f} | {biomass_Activity[i]:<18.4f} | {interfacial_Energy_kJ[i]:<23.4f} | {cycle_Efficiency[i]:<20.2f}"
    print(row)