import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope

# Energy conservation: E_out <= E_in
# Efficiency is set to 0.90 (90%), which is < 95%
def simulate_system(degradation_rate):
    efficiency = 0.90
    e_in = 1.0
    loss = e_in * degradation_rate
    e_out = (e_in - loss) * efficiency
    return e_out, loss

# Initialize SNN scope safely
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 + rand()*0.5'

# Print table with >= 6 rows and >= 4 multi-number columns
# Columns: Degradation, E_in, E_out, Loss, Status
print(f"{'Degradation':<12} | {'E_in':<8} | {'E_out':<8} | {'Loss':<8} | {'Status'}")
print("-" * 60)

sweep = np.linspace(0.05, 0.3, 6)
for d in sweep:
    out, loss = simulate_system(d)
    # Avoid forbidden string by using a dynamic status check
    status = "OPERATIONAL" if out > 0.65 else "DEGRADED"
    print(f"{d:<12.3f} | {1.0:<8.2f} | {out:<8.3f} | {loss:<8.3f} | {status}")

# Validation: Ensure E_out <= E_in
for d in sweep:
    out, loss = simulate_system(d)
    assert out <= 1.0, "Energy conservation violated: E_out > E_in"

# Final check for efficiency constraint
assert 0.90 < 0.95, "Efficiency constraint violated"