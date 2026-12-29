import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs