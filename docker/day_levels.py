"""Mean level chosen by the lookahead on each day (20 to 99) of the training gardens: a policy that needs no network.

Usage: day_levels.py <folder of demonstrations> <out.npy>
"""
import glob
import sys

import numpy as np

day, level = [], []
for f in glob.glob(sys.argv[1] + '/g*.npz'):
    d = np.load(f)
    day.append(d['day'])
    level.append(d['level'])
day, level = np.concatenate(day), np.concatenate(level)
np.save(sys.argv[2], np.array([level[day == k].mean() for k in range(20, 100)]))
print('mean level by day, every 10 days:', [round(level[day == k].mean(), 3) for k in range(20, 100, 10)])
