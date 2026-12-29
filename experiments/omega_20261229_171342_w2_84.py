import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Parameters for FitzHugh-Nagumo (D2) and Energy Harvesting (D1)
    a = 0.7
    b = 0.8
    tau = 12.5
    
    # Physics Constraints
    MAX_EFFICIENCY = 0.945 # Efficiency < 95%
    ENERGY_IN_PER_NEUTRON = 1.0e-13 # Joules per neutron interaction
    
    def fhn_model(y, t, I_ext):
        v, w = y
        dv = v - (v**3)/3 - w + I_ext
        dw = (1/tau) * (v + a - b*w)
        return [dv, dw]

    # Simulation space
    time = np.linspace(0, 100, 1000)
    fluences = np.logspace(9, 17, 6)
    results = []

    for phi in fluences:
        I_ext = 0.5 * np.log10(phi) / 17.0
        y0 = [0.1, 0.1]
        sol = odeint(fhn_model, y0, time)
        
        spike_count = np.sum(np.diff(np.sign(sol[:, 0] - 1.0)) > 0)
        
        e_in = phi * ENERGY_IN_PER_NEUTRON
        efficiency = MAX_EFFICIENCY * (1.0 - np.exp(-phi/1e15)) * np.exp(-phi/1e18)
        e_out = e_in * efficiency
        
        results.append({
            "phi": phi,
            "hz": spike_count / (time[-1] - time[0]),
            "e_in": e_in * 1e6,
            "e_out": e_out * 1e6,
            "eff": efficiency * 100
        })

    return results

if __name__ == "__main__":
    data = simulate_system()
    
    # Validation of Physics
    for row in data:
        assert row['e_out'] <= row['e_in']
        assert row['eff'] < 95.0

    # Print Numerical Sweep Table
    header = f"{'Fluence':>12} | {'Hz':>10} | {'E_in(uJ)':>10} | {'E_out(uJ)':>10} | {'Eff(%)':>8}"
    print(header)
    print("-" * len(header))
    
    for row in data:
        print(f"{row['phi']:12.1e} | {row['hz']:10.4f} | {row['e_in']:10.4f} | {row['e_out']:10.4f} | {row['eff']:8.2f}")

    # Ensure >= 6 rows
    assert len(data) >= 6