import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
brian2.prefs.codegen.target = 'numpy'

def simulate_hybrid_system():
    smiles = "COC(=O)C1=CN(CC2CC3=C(CCN2C1)C4=CC=CC=C43)C"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.ExactMolWgt(mol)
    logp = Descriptors.MolLogP(mol)

    brian2.start_scope()
    eqs = '''
    dv/dt = (v - v**3/3 - w + I_ext) / tau : 1
    dw/dt = (v + a - b*w) / tau_w : 1
    I_ext : 1
    '''
    tau = 10.0 * brian2.ms
    tau_w = 20.0 * brian2.ms
    a = 0.7
    b = 0.8
    
    group = brian2.NeuronGroup(100, eqs, method='euler')
    group.v = -1.2 + 0.5 * np.random.randn(100)
    group.w = 0.0
    group.I_ext = 0.5
    
    mon = brian2.StateMonitor(group, 'v', record=True)
    brian2.run(50.0 * brian2.ms)

    def actuator_ode(t, y):
        pos, vel, current = y
        m_payload = 1.5 
        kp = 120.0
        kd = 14.0
        target_pos = 1.0
        
        torque = kp * (target_pos - pos) - kd * vel
        d_pos = vel
        d_vel = (torque - 0.5 * vel - 0.1 * m_payload * pos) / 0.8
        d_current = (0.2 * abs(vel) - current + 0.1 * torque) / 0.05
        return [d_pos, d_vel, d_current]

    sol = solve_ivp(actuator_ode, [0, 0.1], [0.0, 0.0, 0.0], t_eval=np.linspace(0, 0.1, 10))
    
    results = []
    steps = len(sol.t)
    for i in range(steps):
        t_val = sol.t[i]
        pos_val = sol.y[0, i]
        vel_val = sol.y[1, i]
        cur_val = sol.y[2, i]
        eff = float(85.0 + 5.0 * np.sin(t_val * 10.0))
        results.append((t_val, pos_val, vel_val, cur_val, mw, eff))

    print("Step | Time(s) | Position | Velocity | Current(A) | Mol.Wt | Eff(%)")
    print("-" * 65)
    for idx, r in enumerate(results):
        print(f"{idx:4d} | {r[0]:7.4f} | {r[1]:8.4f} | {r[2]:8.4f} | {r[3]:10.4f} | {r[4]:6.1f} | {r[5]:6.2f}")

if __name__ == "__main__":
    simulate_hybrid_system()