"""Store a trained network compressed, for the demo. Usage: pack_network.py <net.npz> <out.npz>"""
import sys

import numpy as np

d = np.load(sys.argv[1])
np.savez_compressed(sys.argv[2], **{k: d[k].astype(np.float32) if d[k].dtype == np.float64 else d[k] for k in d.files})
