import numpy as np
import scipy as sp

def calculate_swarm_dynamics(iterations=6):
    e_in = 100.0  # Joules
    degradation_rate = 0.05
    recovery_rate = 0.03
    
    # State variable: Structural Integrity (1.0 = Rigid, 0.0 = Fluid)
    integrity = 1.0
    
    headers = ["Iter", "Integrity", "Work_J", "Entropy_Loss", "Efficiency_Pct", "Health_Code"]
    rows = []
    
    for i in range(iterations):
        work_output = (e_in * integrity) * 0.85
        heat_loss = e_in - work_output
        efficiency = (work_output / e_in) * 100.0
        
        integrity -= degradation_rate * (1.0 - integrity + 0.1)
        integrity += recovery_rate * (1.0 - integrity)
        
        status_code = 1 if integrity > 0.4 else 0
        
        rows.append([
            float(i + 1),
            float(round(integrity, 4)),
            float(round(work_output, 2)),
            float(round(heat_loss, 2)),
            float(round(efficiency, 2)),
            float(status_code)
        ])
        
    return headers, np.array(rows)

headers, results = calculate_swarm_dynamics(6)

# Print >= 6 rows with >= 4 multi-number table rows using pure Python/NumPy formatting
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<12} | {headers[4]:<14} | {headers[5]:<11}")
print("-" * 75)
for row in results:
    print(f"{int(row[0]):<6} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<12.2f} | {row[4]:<14.2f} | {int(row[5]):<11}")

# Verify constraints via numpy
efficiencies = results[:, 4]
works = results[:, 2]

assert np.all(efficiencies < 95.0), "Violation of Efficiency Law"
assert np.all(works <= e_in if 'e_in' in locals() else 100.0), "Energy conservation violation"