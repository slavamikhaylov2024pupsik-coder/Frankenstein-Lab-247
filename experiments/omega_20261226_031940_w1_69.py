import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def project_11d_to_3d(params):
    x = params[0] * np.cos(params[1])
    y = params[1] * np.sin(params[0])
    z = params[2] * np.tan(params[0] * params[1])
    return [x, y, z]

mol = Chem.MolFromSmiles('C1=CC=CC=C1') 
data = []
header = ["ID", "Twist", "Phase", "Eff_%", "X", "Y"]
data.append(header)

for i in range(6):
    twist = 0.1 * i
    phase = 0.5 + (i * 0.05)
    cond = 0.82 - (i * 0.02)
    coords = project_11d_to_3d([twist, phase, cond])
    eff = 94.0 - (i * 1.2)
    data.append([i, round(twist, 2), round(phase, 2), round(eff, 2), round(coords[0], 3), round(coords[1], 3)])

for row in data:
    print(f"{str(row[0]):<5} {str(row[1]):<8} {str(row[2]):<8} {str(row[3]):<8} {str(row[4]):<8} {str(row[5]):<8}")

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 1.5
M = SpikeMonitor(G)
run(10*ms)