"""Fast version of the simulator in the authors' branch IRCA_REPRO (commit 0f2e908).

The original loops over 22,500 grid points in Python, which makes the lookahead policy take minutes per garden.
This file does the same arithmetic in the same order with numba, and draws the same random numbers.
check_fast.py compares both, value by value. The plants come from the original code.

Class Garden follows Garden, SimAlphaGardenWrapper and the policy loops of data_collection.py / eval_policy.py.
"""
import os
import random

import numba as nb
import numpy as np

from simulator.plant_type import PlantType
from simulator.sim_globals import (IRRIGATION_AMOUNT, IRR_THRESHOLD, MAX_WATER_LEVEL, NUM_PLANTS,
                                   OVERWATERED_THRESHOLD, PERCENT_NON_PLANT_CENTERS, PERMANENT_WILTING_POINT,
                                   PRUNE_DELAY, PRUNE_RATE, UNDERWATERD_THRESHOLD)

N = 150
REACH = N // 2                       # the growth map of the original ends here
SECTOR_ROWS, SECTOR_COLS = 15, 30
OBS_PER_DAY = int(NUM_PLANTS + PERCENT_NON_PLANT_CENTERS * NUM_PLANTS)
PRUNE_LEVELS = [0.05, 0.1, 0.16, 0.2, 0.3, 0.4]
# enumerate_grid() of the original takes a bound of 0 for "no bound". A plant less than 3 points from the upper or left edge
# therefore gets the whole garden pruned. FIX_EDGE=1 limits it to the window (use another NUMBA_CACHE_DIR with it).
EDGE_MEANS_ALL = os.environ.get('FIX_EDGE', '0') != '1'
EVAPORATION = 0.01 * 0.01 * 0.001

DIST = np.zeros((REACH + 1, REACH + 1))
for _i in range(REACH + 1):
    for _j in range(_i + 1):
        DIST[_i, _j] = DIST[_j, _i] = np.linalg.norm((_i, _j))

PLANT = np.dtype([
    ('type', 'i4'), ('row', 'i4'), ('col', 'i4'), ('stage', 'i4'), ('time', 'i4'), ('points', 'i8'),
    ('c1', 'f8'), ('companion', 'f8'), ('limit', 'f8'), ('radius', 'f8'), ('height', 'f8'), ('reach', 'f8'),
    ('duration', 'i4', 5), ('start_height', 'f8'), ('start_radius', 'f8'),
    ('over', 'i4', 2), ('under', 'i4', 2), ('stress', 'i4', 2), ('wilt', 'f8'),
    ('color', 'f8', 3), ('original', 'f8', 3), ('stopping', 'f8', 3), ('step', 'f8', 3)])


@nb.njit(cache=True)
def mt_next(key, pos):
    """Next 32-bit word of numpy's Mersenne twister."""
    if pos[0] == 624:
        for i in range(624):
            y = (key[i] & 0x80000000) | (key[(i + 1) % 624] & 0x7fffffff)
            key[i] = key[(i + 397) % 624] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
        pos[0] = 0
    y = key[pos[0]]
    pos[0] += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >> 18
    return y & 0xffffffff


@nb.njit(cache=True)
def randint(key, pos, n):
    """np.random.randint(0, n)"""
    if n == 1:
        return 0
    mask = n - 1
    for s in (1, 2, 4, 8, 16):
        mask |= mask >> s
    while True:
        v = mt_next(key, pos) & mask
        if v <= n - 1:
            return v


@nb.njit(cache=True)
def covers(p, r, c, dist):
    dr, dc = abs(r - p.row), abs(c - p.col)
    return dr <= REACH and dc <= REACH and dist[dr, dc] <= p.reach


@nb.njit(cache=True)
def count_points(p, dist):
    n = 0
    k = min(REACH, int(p.reach) + 1)
    for r in range(max(0, p.row - k), min(N, p.row + k + 1)):
        for c in range(max(0, p.col - k), min(N, p.col + k + 1)):
            if dist[abs(r - p.row), abs(c - p.col)] <= p.reach:
                n += 1
    return n


@nb.njit(cache=True)
def tallest(plants, dist, top):
    """top[r, c] = index of the tallest plant over each point, -1 for soil."""
    top[:] = -1
    for i in range(len(plants)):
        p = plants[i]
        k = min(REACH, int(p.reach) + 1)
        for r in range(max(0, p.row - k), min(N, p.row + k + 1)):
            for c in range(max(0, p.col - k), min(N, p.col + k + 1)):
                if dist[abs(r - p.row), abs(c - p.col)] <= p.reach:
                    t = top[r, c]
                    if t < 0 or p.height > plants[t].height:
                        top[r, c] = i


@nb.njit(cache=True)
def prune(plants, row, col, rate, dist, top):
    lr, lc = max(0, row - 2), max(0, col - 2)
    hr, hc = min(row + 2, N - 1), min(col + 2, N - 1)
    if EDGE_MEANS_ALL and not (lr and lc and hr and hc):
        lr, lc, hr, hc = 0, 0, N - 1, N - 1
    chosen = np.zeros(len(plants), nb.boolean)
    if hr - lr > 10:
        tallest(plants, dist, top)
        for r in range(N):
            for c in range(N):
                if top[r, c] >= 0:
                    chosen[top[r, c]] = True
    else:
        for r in range(lr, hr + 1):
            for c in range(lc, hc + 1):
                t = -1
                for i in range(len(plants)):
                    if covers(plants[i], r, c, dist) and (t < 0 or plants[i].height > plants[t].height):
                        t = i
                if t >= 0:
                    chosen[t] = True
    for i in range(len(plants)):
        if chosen[i]:
            plants[i].radius += -(rate * plants[i].radius)
            plants[i].reach = plants[i].radius
            plants[i].points = count_points(plants[i], dist)


@nb.njit(cache=True)
def fade(p):
    """Plant.get_new_color"""
    for k in range(2):
        if p.step[k] > 0:
            p.color[k] = min(p.color[k] + p.step[k], p.stopping[k])
        elif p.step[k] < 0:
            p.color[k] = max(p.color[k] + p.step[k], p.stopping[k])
    p.color[2] += p.step[2]


@nb.njit(cache=True)
def desired(p, sun):
    if p.stage == 4:
        return 0.0
    amount = sun ** 0.5
    if p.stage == 3:
        return (1 - p.time / p.duration[3]) * amount
    return amount


@nb.njit(cache=True)
def grow(p, sun, water, available):
    """Growth of one plant and its change of stage: Garden.grow_plant, Plant.reset and plant_stage.py"""
    up = out = 0.0
    s = p.stage
    died = False
    if s == 0:
        if p.time == p.duration[0] - 1:
            up, out = p.start_height, p.start_radius
    elif s == 1 or s == 2:
        k = s - 1
        want = desired(p, sun)
        factor = 0.8 ** (1 / 5) - 1
        too_wet = available > OVERWATERED_THRESHOLD * want
        too_dry = water < UNDERWATERD_THRESHOLD * want
        healthy = False
        if p.over[k]:
            if too_wet:
                p.stress[k] += 1
                out = factor * p.radius
            else:
                p.stress[k] = 0
                p.over[k] = 0
        elif p.under[k]:
            if too_dry:
                p.stress[k] += 1
                out = factor * p.radius
            else:
                p.stress[k] = 0
                p.under[k] = 0
        elif too_wet:
            p.over[k] = 1
            p.stress[k] += 1
            out = factor * p.radius
        elif too_dry:
            p.under[k] = 1
            p.stress[k] += 1
            out = factor * p.radius
        else:
            healthy = True
            if s == 1:
                g = p.c1 * water * p.companion * (1 - p.radius / p.limit)   # last two: master only
                ratio = min(max(0.3, sun / p.points), 0.7)
                up, out = (1 - ratio) * g, ratio * g
        if healthy:
            p.color[:] = p.original
        else:
            fade(p)
        died = (p.over[k] or p.under[k]) and p.stress[k] >= 5
    elif s == 3:
        out = (p.wilt - 1) * p.radius
    if up:
        p.height += up
    if out:
        p.radius = min(p.radius + out, p.limit)
    # change of stage
    if s == 3:
        fade(p)
    new = s
    if s < 4:
        p.time += 1
        if died:
            new = 4
        elif p.time >= p.duration[s]:
            new = s + 1
    if new != s:
        p.stage = new
        p.time = 0
        if new == 2:
            p.over[1], p.under[1], p.stress[1] = p.over[0], p.under[0], p.stress[0]
        if new == 3:
            eps = 1e-10 if p.radius == 0 else 0.0
            p.wilt = (min(p.radius / 2, 2) / (p.radius + eps)) ** (1 / p.duration[3])


@nb.njit(cache=True)
def day_step(plants, water, health, day, rate, amount, centers, actions, key, pos, dist, top, order_buf):
    """Garden.perform_timestep. order_buf: (n, n points of work space)."""
    n = len(plants)
    add = np.float64(amount / ((2 * IRR_THRESHOLD + 1) * (2 * IRR_THRESHOLD + 1) / 10000 * 0.35))
    for a in range(len(actions)):
        r0, c0 = centers[a]
        if actions[a] == 1 or actions[a] == 3:
            for r in range(max(0, r0 - IRR_THRESHOLD), min(N, r0 + IRR_THRESHOLD + 1)):
                for c in range(max(0, c0 - IRR_THRESHOLD), min(N, c0 + IRR_THRESHOLD + 1)):
                    water[r, c] = min(np.float32(water[r, c] + np.float32(add)), np.float32(MAX_WATER_LEVEL))
        if (actions[a] == 2 or actions[a] == 3) and day >= PRUNE_DELAY:
            prune(plants, r0, c0, rate, dist, top)

    # light: the three tallest plants over a point get 1, 1/2 and 1/4
    count = np.zeros((N, N), np.int32)
    for i in range(n):
        p = plants[i]
        k = min(REACH, int(p.reach) + 1)
        for r in range(max(0, p.row - k), min(N, p.row + k + 1)):
            for c in range(max(0, p.col - k), min(N, p.col + k + 1)):
                if dist[abs(r - p.row), abs(c - p.col)] <= p.reach:
                    order_buf[r, c, count[r, c]] = i
                    count[r, c] += 1
    sun = np.zeros(n)
    for r in range(N):
        for c in range(N):
            m = count[r, c]
            if m == 0:
                continue
            i1 = i2 = i3 = -1
            for j in range(m):
                i = order_buf[r, c, j]
                h = plants[i].height
                if i1 < 0 or h > plants[i1].height:
                    i1, i2, i3 = i, i1, i2
                elif i2 < 0 or h > plants[i2].height:
                    i2, i3 = i, i2
                elif i3 < 0 or h > plants[i3].height:
                    i3 = i
            sun[i1] += 1.0
            if i2 >= 0:
                sun[i2] += 0.5
            if i3 >= 0:
                sun[i3] += 0.25

    # water
    got, available, share = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        share[i] = desired(plants[i], sun[i]) / plants[i].points
    for r in range(N):
        for c in range(N):
            m = count[r, c]
            w = water[r, c]
            for j in range(m):
                available[order_buf[r, c, j]] += w
            while np.float64(w) > PERMANENT_WILTING_POINT and m > 0:
                j = randint(key, pos, m)
                i = order_buf[r, c, j]
                if sun[i] > 0:
                    absorbed = min(np.float64(w), share[i])
                    got[i] += absorbed
                    w = np.float32(np.float64(w) - absorbed)
                m -= 1
                for q in range(j, m):
                    order_buf[r, c, q] = order_buf[r, c, q + 1]
            water[r, c] = np.float32(max(0.0, np.float64(w) - EVAPORATION))

    for i in range(n):
        grow(plants[i], sun[i], got[i], available[i])
        plants[i].reach = plants[i].radius
        plants[i].points = count_points(plants[i], dist)
    tallest(plants, dist, top)

    # health, only inside the visited sectors
    seen = np.zeros((N, N), nb.boolean)
    for a in range(len(actions)):
        r0, c0 = centers[a]
        lr, lc = max(0, r0 - 7), max(0, c0 - 15)
        hr, hc = min(r0 + 7, N - 1), min(c0 + 15, N - 1)
        if not (lr and lc):
            seen[:] = True
            break
        seen[lr:hr + 1, lc:hc + 1] = True
    for r in range(N):
        for c in range(N):
            if not seen[r, c]:
                continue
            t = top[r, c]
            h = 0
            if t >= 0:
                p = plants[t]
                if p.stage == 0:
                    h = 2
                elif p.stage <= 2:
                    k = p.stage - 1
                    h = 3 if p.over[k] else (1 if p.under[k] else 2)
            health[r, c] = h


@nb.njit(cache=True)
def decide(plants, water, health, top, cover, centers, may_prune, actions):
    """analytic_policy.policy for a list of sector centers on an unchanged garden."""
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
        alive = dry = wet = False
        extra = 0.0
        for r in range(max(0, r0 - 5), min(N, r0 + 5)):
            for c in range(max(0, c0 - 5), min(N, c0 + 5)):
                h = health[r, c]
                alive |= h != 0
                dry |= h == 1
                if h == 3:
                    wet = True
                    extra += water[r, c]
        if alive:
            if dry:
                action += 1
            else:
                s = 0.0
                for r in range(max(0, r0 - 7), min(N, r0 + 8)):
                    for c in range(max(0, c0 - 15), min(N, c0 + 15)):
                        s += water[r, c]
                if wet:
                    s += extra
                if s < SECTOR_ROWS * SECTOR_COLS * MAX_WATER_LEVEL:
                    action += 1
        actions[a] = action


def _entropy(p):
    p = p[p > 0]
    return float(np.sum(-p * np.log(p)))


class Garden:
    """One garden. seed selects plants, places and initial water; run_seed the order of the sectors and
    the sharing of water (the original takes these from Python's unseeded generator)."""

    def __init__(self, seed, run_seed=0):
        self.kind = PlantType()
        objs = self.kind.get_random_plants(seed, N, N, SECTOR_ROWS, SECTOR_COLS)
        self.types = len(self.kind.plant_names)
        self.water = np.zeros((N, N), np.float32)
        self.water[:] = np.random.normal(0.4, 0.1, (N, N))
        self.health = np.zeros((N, N), np.int32)
        index = [self.kind.plant_names.index(o.type) for o in objs]
        order = sorted(range(len(objs)), key=lambda i: (index[i], i))
        self.plants = np.zeros(len(objs), PLANT).view(np.recarray)
        for q, i in enumerate(order):
            self._load(self.plants[q], objs[i], index[i])
        self.centers = np.array(self.kind.plant_centers, np.int64)
        self.others = np.array(self.kind.non_plant_centers, np.int64)
        self.top = np.zeros((N, N), np.int32)
        self.buf = np.zeros((N, N, len(objs)), np.int16)
        tallest(self.plants, DIST, self.top)
        self.day = 0
        self.rate = PRUNE_RATE
        self.rng = random.Random(run_seed)
        self.coverage, self.diversity, self.mme, self.water_use = [], [], [], []
        self._plan = None
        self.last_options = None

    @staticmethod
    def _load(p, o, kind):
        p['type'], p['row'], p['col'], p['stage'], p['time'], p['points'] = kind, o.row, o.col, 0, 0, 1
        p['c1'] = o.c1
        p['companion'], p['limit'] = getattr(o, 'companionship_factor', 1.0), getattr(o, 'max_radius', np.inf)
        p['duration'] = [s.duration for s in o.stages]
        p['start_height'], p['start_radius'] = o.stages[0].start_height, o.stages[0].start_radius
        p['color'], p['original'], p['stopping'], p['step'] = o.color, o.color, o.stopping_color, o.color_step

    def cover(self):
        """Visible points of each plant type."""
        t = self.top[self.top >= 0]
        return np.bincount(self.plants['type'][t], minlength=self.types).astype(float)

    def cover_with_soil(self):
        c = self.cover()
        return np.append(N * N - c.sum(), c)

    def type_grid(self):
        """0 = soil, k + 1 = plant type k"""
        return np.where(self.top >= 0, self.plants['type'][self.top] + 1, 0).astype(np.uint8)

    @staticmethod
    def scores(cover):
        total = cover.sum()
        coverage = total / (N * N)
        diversity = _entropy(cover / total) / np.log(len(cover))
        mme = _entropy(np.append(N * N - total, cover) / (N * N)) / np.log(len(cover) + 1)
        return coverage, diversity, mme

    def sectors(self):
        """The 110 sector centers of one day: SimAlphaGardenWrapper.get_data_collection_state"""
        a, b = np.arange(len(self.centers)), np.arange(len(self.others))
        out = np.zeros((OBS_PER_DAY, 2), np.int64)
        for i in range(OBS_PER_DAY):
            np.random.seed(self.rng.randint(0, 99999999))
            if i <= len(self.centers) and len(a) > 0:
                np.random.shuffle(a)
                out[i], a = self.centers[a[0]], a[1:]
            else:
                np.random.shuffle(b)
                out[i], b = self.others[b[0]], b[1:]
        return out

    def lookahead(self):
        """Coverage and diversity after one simulated day for each prune level: wrapper_analytic_policy.py"""
        if self._plan is None:              # np.random.seed(0) there makes the sectors the same every day
            np.random.seed(0)
            a, b = np.arange(len(self.centers)), np.arange(len(self.others))
            plan = np.zeros((OBS_PER_DAY, 2), np.int64)
            for i in range(OBS_PER_DAY):
                if np.random.rand(1)[0] > PERCENT_NON_PLANT_CENTERS:
                    np.random.shuffle(a)
                    plan[i] = self.centers[a[0]]
                else:
                    np.random.shuffle(b)
                    plan[i] = self.others[b[0]]
            self._plan = plan, np.random.get_state()
        centers, state = self._plan
        actions = np.zeros(OBS_PER_DAY, np.int64)
        # the original passes the step number of the first sector, so nothing is pruned on day 20
        decide(self.plants, self.water, self.health, self.top, self.cover(), centers, self.day > PRUNE_DELAY, actions)
        out = []
        for level in PRUNE_LEVELS:
            plants, water, health, top = self.plants.copy(), self.water.copy(), self.health.copy(), self.top.copy()
            day_step(plants, water, health, self.day, level, IRRIGATION_AMOUNT, centers, actions,
                     state[1].astype(np.uint32).copy(), np.array([state[2]]), DIST, top, self.buf)
            t = top[top >= 0]
            out.append(self.scores(np.bincount(plants['type'][t], minlength=self.types).astype(float)))
        return np.array(out)

    def choose(self):
        """Variable Pruning: the level with the best weighted sum of coverage and diversity."""
        options = self.lookahead()
        w1 = (self.day - PRUNE_DELAY) / 50
        value = (1 - w1) * options[:, 0] + w1 * options[:, 1]
        self.last_options = options, value
        return PRUNE_LEVELS[int(np.argmax(value))]

    def step(self, policy='analytic'):
        """One day. policy 'water': water everywhere, no pruning."""
        centers = self.sectors()
        actions = np.ones(OBS_PER_DAY, np.int64)
        if policy == 'analytic':
            cover = self.cover()
            decide(self.plants, self.water, self.health, self.top, cover, centers, self.day >= PRUNE_DELAY, actions)
            if self.day == PRUNE_DELAY:     # the very first step of day 20 does not prune yet
                decide(self.plants, self.water, self.health, self.top, cover, centers[:1], False, actions[:1])
        state = np.random.get_state()
        day_step(self.plants, self.water, self.health, self.day, self.rate, IRRIGATION_AMOUNT, centers, actions,
                 state[1].astype(np.uint32).copy(), np.array([state[2]]), DIST, self.top, self.buf)
        c, d, m = self.scores(self.cover())
        self.coverage.append(c)
        self.diversity.append(d)
        self.mme.append(m)
        self.water_use.append(IRRIGATION_AMOUNT * np.sum(actions % 2) / len(actions))
        self.day += 1
        return centers, actions
