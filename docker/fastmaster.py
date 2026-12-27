"""Fast version of the simulator of the master branch (used for the seed placement), built on fastgarden.py.

It differs from the ICRA branch in the soil water: random gain of each irrigation and random evaporation of each point.
The caller must put the master simulator on sys.path and use a separate NUMBA_CACHE_DIR, because the constants differ.
check_master() compares it with the original code.
"""
import random

import numba as nb
import numpy as np

import fastgarden as fg
from fastgarden import DIST, N, grow, count_points, desired, mt_next, prune, randint, tallest
from simulator import sim_globals as sg


@nb.njit(cache=True)
def gauss(key, pos, spare):
    """np.random.normal(0, 1). spare: [has one, value]"""
    if spare[0]:
        spare[0] = 0.0
        return spare[1]
    while True:
        a, b = mt_next(key, pos) >> 5, mt_next(key, pos) >> 6
        x1 = 2.0 * ((a * 67108864.0 + b) / 9007199254740992.0) - 1.0
        a, b = mt_next(key, pos) >> 5, mt_next(key, pos) >> 6
        x2 = 2.0 * ((a * 67108864.0 + b) / 9007199254740992.0) - 1.0
        r2 = x1 * x1 + x2 * x2
        if 0.0 < r2 < 1.0:
            break
    f = np.sqrt(-2.0 * np.log(r2) / r2)
    spare[0], spare[1] = 1.0, f * x1
    return f * x2


@nb.njit(cache=True)
def day_step(plants, water, health, last, day, rate, gain, centers, actions, key, pos, spare, dist, top, buf):
    n = len(plants)
    last += 1
    for a in range(len(actions)):
        r0, c0 = centers[a]
        if actions[a] == 1 or actions[a] == 3:
            s = max(0.0, gain + 0.0054 * gauss(key, pos, spare))
            part = 1 / 32
            for radius in (8, 7, 6, 5, 4):
                for r in range(max(0, r0 - radius), min(N, r0 + radius + 1)):
                    for c in range(max(0, c0 - radius), min(N, c0 + radius + 1)):
                        if np.sqrt((r0 - r) ** 2 + (c0 - c) ** 2) <= radius:
                            water[r, c] = np.float32(np.float64(water[r, c]) + part * s)
                            last[r, c] = 0
                part *= 2
            for r in range(max(0, r0 - 9), min(N, r0 + 10)):
                for c in range(max(0, c0 - 9), min(N, c0 + 10)):
                    water[r, c] = min(water[r, c], np.float32(sg.MAX_WATER_LEVEL))
        if (actions[a] == 2 or actions[a] == 3) and day >= sg.PRUNE_DELAY:
            prune(plants, r0, c0, rate, dist, top)
    sun, got, available, share = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    count = np.zeros((N, N), np.int32)
    for r in range(N):
        for c in range(N):
            i1 = i2 = i3 = -1
            for i in range(n):
                if not fg.covers(plants[i], r, c, dist):
                    continue
                buf[r, c, count[r, c]] = i
                count[r, c] += 1
                h = plants[i].height
                if i1 < 0 or h > plants[i1].height:
                    i1, i2, i3 = i, i1, i2
                elif i2 < 0 or h > plants[i2].height:
                    i2, i3 = i, i2
                elif i3 < 0 or h > plants[i3].height:
                    i3 = i
            if i1 >= 0:
                sun[i1] += 1.0
            if i2 >= 0:
                sun[i2] += 0.5
            if i3 >= 0:
                sun[i3] += 0.25
    for i in range(n):
        share[i] = desired(plants[i], sun[i]) / plants[i].points
    for r in range(N):
        for c in range(N):
            m = count[r, c]
            w = water[r, c]
            for j in range(m):
                available[buf[r, c, j]] += w
            while np.float64(w) > sg.PERMANENT_WILTING_POINT and m > 0:
                j = randint(key, pos, m)
                i = buf[r, c, j]
                if sun[i] > 0:
                    absorbed = min(np.float64(w), share[i])
                    got[i] += absorbed
                    w = np.float32(np.float64(w) - absorbed * (1 / 15))
                m -= 1
                for q in range(j, m):
                    buf[r, c, q] = buf[r, c, q + 1]
            z = gauss(key, pos, spare)
            s = max(0.0, 0.042 + 0.0048 * z) if last[r, c] == 0 else max(0.0, 0.01 + 0.0001 * z)
            water[r, c] = np.float32(max(0.0, np.float64(w) - s))
    for i in range(n):
        grow(plants[i], sun[i], got[i], available[i])
        plants[i].reach = plants[i].radius
        plants[i].points = count_points(plants[i], dist)
    tallest(plants, dist, top)
    seen = np.zeros((N, N), nb.boolean)
    for a in range(len(actions)):
        r0, c0 = centers[a]
        lr, lc = max(0, r0 - 7), max(0, c0 - 15)
        if not (lr and lc):
            seen[:] = True
            break
        seen[lr:min(r0 + 7, N - 1) + 1, lc:min(c0 + 15, N - 1) + 1] = True
    for r in range(N):
        for c in range(N):
            if seen[r, c]:
                h = 0
                if top[r, c] >= 0:
                    p = plants[top[r, c]]
                    if p.stage == 0:
                        h = 2
                    elif p.stage <= 2:
                        h = 3 if p.over[p.stage - 1] else (1 if p.under[p.stage - 1] else 2)
                health[r, c] = h


@nb.njit(cache=True)
def decide(plants, water, health, top, cover, centers, may_prune, actions):
    """analytic_policy.policy of master: as in the branch, with a larger window for the state of the plants"""
    total = cover.sum()
    for a in range(len(centers)):
        r0, c0 = centers[a]
        action = 0
        if may_prune:
            for t in range(len(cover)):
                if cover[t] / total > 0.17:
                    area = 0
                    for r in range(max(0, r0 - 2), min(N, r0 + 3)):
                        for c in range(max(0, c0 - 3), min(N, c0 + 2)):
                            if top[r, c] >= 0 and plants[top[r, c]].type == t:
                                area += 1
                    if area > 20:
                        action += 2
        alive = dry = False
        extra = total_water = 0.0
        for r in range(max(0, r0 - 7), min(N, r0 + 8)):
            for c in range(max(0, c0 - 15), min(N, c0 + 15)):
                total_water += water[r, c]
                if c0 - 9 <= c < c0 + 9:
                    alive |= health[r, c] != 0
                    dry |= health[r, c] == 1
                    if health[r, c] == 3:
                        extra += water[r, c]
        if alive and (dry or total_water + extra < 15 * 30 * sg.MAX_WATER_LEVEL):
            action += 1
        actions[a] = action


class MasterGarden:
    def __init__(self, seed, run_seed, layout_file, scatter):
        from simulator.plant_type import PlantType
        kind = PlantType()
        objs = kind.get_plant_seeds(seed, N, N, 15, 30, randomize_seed_coords=scatter,
                                    plant_seed_config_file_path=layout_file)
        self.water = np.clip(np.random.normal(0.2, 0.04, (N, N)).astype(np.float64), 0,
                             sg.MAX_WATER_LEVEL).astype(np.float32)
        self.health = np.zeros((N, N), np.int32)
        self.last = np.ones((N, N), np.int32)
        index = [kind.plant_names.index(o.type) for o in objs]
        self.plants = np.zeros(len(objs), fg.PLANT).view(np.recarray)
        for q, i in enumerate(sorted(range(len(objs)), key=lambda i: (index[i], i))):
            fg.Garden._load(self.plants[q], objs[i], index[i])
        self.centers, self.others = np.array(kind.plant_centers), np.array(kind.non_plant_centers)
        self.top = np.zeros((N, N), np.int32)
        self.buf = np.zeros((N, N, len(objs)), np.int16)
        tallest(self.plants, DIST, self.top)
        self.types, self.day, self.rate, self.rng = 10, 0, sg.PRUNE_RATE, random.Random(run_seed)
        self.per_day = len(objs) + int(0.1 * len(objs))
        self.gain = (sg.IRRIGATION_AMOUNT / (np.pi * (sg.IRR_THRESHOLD ** 2) / 10000 * sg.SOIL_DEPTH)) * 1.175
        self.coverage, self.diversity, self.mme = [], [], []

    cover = fg.Garden.cover
    type_grid = fg.Garden.type_grid

    def step(self, policy='ba'):
        a, b = np.arange(len(self.centers)), np.arange(len(self.others))
        centers = np.zeros((self.per_day, 2), np.int64)
        for i in range(self.per_day):
            np.random.seed(self.rng.randint(0, 99999999))
            if i <= len(self.centers) and len(a) > 0:
                np.random.shuffle(a)
                centers[i], a = self.centers[a[0]], a[1:]
            else:
                np.random.shuffle(b)
                centers[i], b = self.others[b[0]], b[1:]
        actions = np.ones(self.per_day, np.int64)
        if policy == 'ba':
            cover = self.cover()
            decide(self.plants, self.water, self.health, self.top, cover, centers, self.day >= sg.PRUNE_DELAY, actions)
            if self.day == sg.PRUNE_DELAY:
                decide(self.plants, self.water, self.health, self.top, cover, centers[:1], False, actions[:1])
        state = np.random.get_state()
        day_step(self.plants, self.water, self.health, self.last, self.day, self.rate, self.gain, centers, actions,
                 state[1].astype(np.uint32).copy(), np.array([state[2]]), np.zeros(2), DIST, self.top, self.buf)
        c, d, m = fg.Garden.scores(self.cover())
        self.coverage.append(c)
        self.diversity.append(d)
        self.mme.append(m)
        self.day += 1
