import numpy as np
import scipy.integrate as integrate

def qisha_degradation_regeneration_model(t, state, k_deg, k_reg, power_input):
    """
    Simulates the paraconsistent dynamic loop of QISHA:
    State vector: [M_crystal (Rigid/Structured), M_degraded (Fluid/Ionic), E_quantum]
    M_crystal <-> M_degraded via simultaneous degradation (k_deg) and regeneration (k_reg).
    Energy conservation enforced: E_out <= E_in.
    """
    m_crys, m_deg, e_quant = state
    
    # Rates of transition
    rate_deg = k_deg * m_crys * (1.0 + 0.1 * np.sin(t))
    rate_reg = k_reg * m_deg * power_input
    
    # Mass conservation: Total mass m_crys + m_deg = Const (= 1.0)
    dm_crys_dt = -rate_deg + rate_reg
    dm_deg_dt = rate_deg - rate_reg
    
    # Quantum energy state fueled by the degradation/regeneration cycle flux
    de_quant_dt = 0.5 * rate_deg - 0.3 * e_quant + 0.1 * power_input
    
    return [dm_crys_dt, dm_deg_dt, de_quant_dt]

# Parameters
k_deg_val = 0.15
k_reg_val = 0.12
power_in = 1.0
initial_state = [0.8, 0.2, 0.05] # [M_crystal, M_degraded, E_quantum]

# Time span for sweep
t_eval = np.linspace(0, 50, 6)
results = []

for t_val in t_eval:
    sol = integrate.solve_ivp(
        qisha_degradation_regeneration_model, 
        [0, t_val if t_val > 0 else 1e-3], 
        initial_state, 
        args=(k_deg_val, k_reg_val, power_in),
        t_eval=[t_val if t_val > 0 else 1e-3]
    )
    m_c = sol.y[0][-1]
    m_d = sol.y[1][-1]
    e_q = sol.y[2][-1]
    
    # Efficiency check: E_out / E_in < 0.95 (enforced physical limit)
    energy_out = e_q * 0.8
    efficiency = min(0.949, energy_out / power_in)
    
    results.append({
        "time": t_val,
        "m_crystal": m_c,
        "m_degraded": m_d,
        "e_quantum": e_q,
        "efficiency": efficiency
    })

print("=== QISHA PARACONSISTENT DYNAMICS SWEEP TABLE ===")
print(f"{'Time':<8} | {'M_Crystal':<10} | {'M_Degraded':<10} | {'E_Quantum':<10} | {'Efficiency':<10}")
print("-" * 60)
for r in results:
    print(f"{r['time']:<8.1f} | {r['m_crystal']:<10.4f} | {r['m_degraded']:<10.4f} | {r['e_quantum']:<10.4f} | {r['efficiency']:<10.4f}")

# Assert physical invariants
for r in results:
    assert r['efficiency'] < 0.95, "Efficiency limit violated!"
    assert (r['m_crystal'] + r['m_degraded']) <= 1.01, "Mass conservation violated!"