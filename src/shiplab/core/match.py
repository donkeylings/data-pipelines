"""Compare radar dots with broadcasts. match.py dots.npz ships.json still.json earlier.npz[,more] image.tiff startms,endms pass-heading out.json"""

import sys, json, numpy as np, rasterio
from rasterio.warp import transform

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import radar

dots, ships, still, ref, img, T0, HEAD, out = sys.argv[1:]
TA, TB = map(float, T0.split(","))
T0 = (TA + TB) / 2
HEAD = np.radians(float(HEAD))
D = np.load(dots)["D"]
radar.setup(img)
WIDE = radar.WIDE
to, h, w = radar.fit(img)
with rasterio.open(img) as q:
    raw = (
        q.read(1, out_shape=(h // 20, w)) > 0
    )  # the image has empty borders, find where each row really starts and ends
first = np.where(raw.any(1), raw.argmax(1), w)
last = np.where(raw.any(1), w - 1 - raw[:, ::-1].argmax(1), -1)
rows = np.where(raw.any(1))[0]


def inside(q, m):  # at least m image pixels from the edge
    if np.isnan(q).any() or not rows[0] * 20 + m <= q[0] <= rows[-1] * 20 + 19 - m:
        return False
    k = min(max(int(q[0] / 20), 0), len(first) - 1)
    return first[k] + m <= q[1] <= last[k] - m


EDGE = 12 if WIDE else 40  # 400 to 500 m
utm = lambda lo, la: np.array(transform("EPSG:4326", "EPSG:32635", list(lo), list(la))).T.reshape(-1, 2)
geo = lambda x, y: np.array(transform("EPSG:32635", "EPSG:4326", list(x), list(y))).T.reshape(-1, 2)
up = np.array([np.sin(HEAD), np.cos(HEAD)])
look = HEAD + np.pi / 2  # flight and look direction (right-looking)
S = []
for s in json.load(open(ships)):
    p = np.array([[a[0], a[1], a[2], a[3] if a[3] < 60 else 0, a[4]] for a in s["p"]])
    p = p[np.unique(p[:, 0], return_index=True)[1]]
    i = np.abs(p[:, 0] - T0).argmin()
    dt = abs(p[i, 0] - T0) / 6e4
    if dt > 10:
        continue
    nb = p[max(i - 2, 0) : i + 3]  # a position that leaps about is spoofed or broken: no use comparing it
    if (
        len(nb) > 2
        and np.median(
            np.hypot(np.diff(nb[:, 1]) * 111.3 * np.cos(np.radians(nb[0, 2])), np.diff(nb[:, 2]) * 111.2)
            / np.maximum(np.diff(nb[:, 0]) / 36e5, 0.005)
        )
        > 110
    ):
        print("  leaping position:", s.get("n"))
        continue
    lo, la = np.interp(T0, p[:, 0], p[:, 1]), np.interp(T0, p[:, 0], p[:, 2])
    x, y = utm([lo], [la])[0]
    k = np.searchsorted(p[:, 0], T0)
    gap = 0 < k < len(p) and p[k, 0] - p[k - 1, 0] > 12e5
    if gap:
        x, y = utm([p[i, 1]], [p[i, 2]])[0]  # a long silence on one side: go by the nearer position alone
    if gap or T0 < p[0, 0] or T0 > p[-1, 0]:  # not heard on both sides: carry on at last speed
        g = (T0 - p[i, 0]) / 1e3 * p[i, 3] * 0.5144
        c = np.radians(p[i, 4])
        x += g * np.sin(c)
        y += g * np.cos(c)
    q = to(x, y)
    v = p[i, 3] * 0.5144
    c = np.radians(p[i, 4])
    if not np.isnan(q).any() and p[i, 3] > 1:
        g = (TA + min(max(q[0] / h, 0), 1) * (TB - TA) - T0) / 1e3
        x += g * v * np.sin(c)
        y += g * v * np.cos(c)  # each line has its own moment
    if np.isnan(q).any():
        continue
    edge = not inside(q, EDGE)  # can explain a dot, but isn't counted
    if not (radar.X0 < x < radar.X1 and radar.Y0 < y < radar.Y1):
        continue
    f = q[1] / w
    inc = np.radians(19 + 28 * f if WIDE else 30.5 + 15.5 * f)  # viewing angle grows across the image
    off = (
        -p[i, 3] * 0.5144 * np.cos(np.radians(p[i, 4]) - look) * np.sin(inc) / 7500 * (740e3 / np.cos(inc))
    )  # moving ships appear shifted along the flight path
    S.append(
        dict(
            m=s["m"],
            n=s.get("n", ""),
            t=s.get("t", 0),
            len=s.get("len", 0),
            d=s.get("d", ""),
            imo=s.get("imo", 0),
            x=x,
            y=y,
            edge=edge,
            sog=p[i, 3],
            px=x + off * up[0],
            py=y + off * up[1],
            dt=dt,
        )
    )
P = np.array([[s["px"], s["py"]] for s in S]).reshape(-1, 2)
d = np.hypot(P[:, None, 0] - D[:, 0], P[:, None, 1] - D[:, 1])
ds = radar.shore(sys.argv[0].rsplit("/", 1)[0] + "/land100.json")
sea = lambda x, y: ds[
    np.clip(((radar.Y1 - np.asarray(y)) / 100).astype(int), 0, ds.shape[0] - 1),
    np.clip(((np.asarray(x) - radar.X0) / 100).astype(int), 0, ds.shape[1] - 1),
]
tol = np.array([250 + s["sog"] * 12 + s["dt"] * (8 if s["sog"] < 1 else 60) for s in S])
used = set()
hit = {}
for i, j in sorted(
    ((i, j) for i, j in zip(*np.where(d < tol[:, None]))), key=lambda ij: d[ij] - 3 * min(D[ij[1], 2], 60)
):
    if i not in hit and j not in used:
        hit[i] = j
        used.add(j)
for i in range(len(S)):  # two ships side by side, such as a pilot boat at work, make one dot
    if i in hit:
        continue
    c = [
        j
        for j in np.where(d[i] < tol[i])[0]
        if j in used
        and any(hit[k] == j and np.hypot(S[k]["x"] - S[i]["x"], S[k]["y"] - S[i]["y"]) < 300 for k in hit)
    ]
    if c:
        hit[i] = c[int(np.argmin(d[i, c]))]
for i in range(len(S)):  # then a dot nobody took, a little further off
    if i in hit:
        continue
    far = max(
        tol[i], 450, 1000 if S[i]["dt"] > 2 and S[i]["sog"] > 1 else 0
    )  # last heard a few minutes off: it may have turned or slowed since
    c = [
        j
        for j in np.where(d[i] < far)[0]
        if j not in used and D[j, 2] >= (14 if d[i, j] < max(tol[i], 450) else 40)
    ]
    if c:
        hit[i] = c[int(np.argmin(d[i, c]))]
        used.add(hit[i])
near = lambda j, Q, r: len(Q) and np.hypot(Q[:, 0] - D[j, 0], Q[:, 1] - D[j, 1]).min() < r
st = np.array(json.load(open(still)))
st = utm(st[:, 0], st[:, 1]) if len(st) else st
name = lambda f: f.rsplit("/", 1)[-1][:-4]
R = np.concatenate(
    [np.load(f)["D"][:, :2] for f in ref.split(",") if name(f)[:2] != "20"]
)  # old images: what is there too is a rock, a buoy or a structure
NEW = {
    name(f): np.load(f)["D"][:, :2] for f in ref.split(",") if name(f)[:2] == "20"
}  # this winter's images: a silent ship at anchor shows in many of them, so never hide those
again = lambda j: sorted(n for n, Q in NEW.items() if near(j, Q, 240 if WIDE else 160))
C = D[
    (D[:, 6] > 5000) & ~(np.array([near(j, R, 240) for j in range(len(D))], bool))
]  # open-sea dots that aren't rocks
rough = lambda j: (
    n := np.hypot(C[:, 0] - D[j, 0], C[:, 1] - D[j, 1]) < 15000,
    int(n.sum()),
    int((n & (C[:, 2] < 14)).sum()),
)[1:]  # dots within 15 km, and the weak ones among them
left = dict(faint=0, waves=0, ship=0, fixed=0, anchored=0, ghost=0, shore=0)
U = []
B = D[D[:, 2] > 60]
for j in range(len(D)):
    if j in used or not inside(to(D[j, 0], D[j, 1]), EDGE):
        continue
    if (
        D[j, 2] < (18 if WIDE else 14)
        or D[j, 3] < (8 if WIDE else 4)
        or WIDE
        and D[j, 4] > 100 * D[j, 3] ** 0.5
    ):
        left["faint"] += 1
        continue
    if (d[:, j] < np.maximum(tol, 600)).any():
        left["ship"] += 1
        continue
    if geo([D[j, 0]], [D[j, 1]])[0][0] > 30.4 or D[j, 4] > 900:
        left["faint"] += 1
        continue  # Lake Ladoga, or the edge of a bright band
    lo, la = geo([D[j, 0]], [D[j, 1]])[0]
    if lo < 20.1 or la < (58.6 if lo < 23.5 else 59) or la > 61.2:
        left["faint"] += 1
        continue  # no ship recording there, or Lake Peipus
    if near(j, R, 240 if WIDE else 160):
        left["fixed"] += 1
        continue
    if near(j, st, 350):
        left["anchored"] += 1
        continue
    v = B[:, :2] - D[j, :2]
    al = np.abs(v @ up)
    ac = np.abs(v @ np.array([up[1], -up[0]]))
    if ((al > 2500) & (al < 6500) & (ac < 400) & (B[:, 2] > 4 * D[j, 2])).any():
        left["ghost"] += 1
        continue
    if D[j, 6] < 5000:
        left["shore"] += 1
        continue
    rc = np.ravel(to([D[j, 0]], [D[j, 1]]))
    e = np.nan_to_num(min(rc[0], h - 1 - rc[0], rc[1], w - 1 - rc[1]) * (40 if WIDE else 10), nan=0.0)
    if D[j, 2] < 30 and e < 2500:
        left["edge"] = left.get("edge", 0) + 1
        print("  edge", D[j, :4].round(), round(float(e)), "m")
        continue  # the sensor's own noise shows along the border
    a, b = rough(j)
    if a > 20 or D[j, 2] < 25 and b > 6:
        left["waves"] += 1
        continue  # rough sea makes swarms of weak dots
    U.append(j)
if left["waves"] > 9:
    V = [j for j in U if D[j, 2] >= 30]
    left["waves"] += len(U) - len(V)
    U = V  # in a storm only clear dots count
F = sea(P[:, 0], P[:, 1])
G = [i for i in range(len(S)) if F[i] > 1000 and not S[i]["edge"]]
M = [i for i in G if i in hit]
X = [i for i in G if i not in hit]
print(
    "broadcasting at sea",
    len(G),
    "matched",
    len(M),
    "median offset",
    np.median([d[i, hit[i]] for i in M]).round(),
    "moving",
    np.median([d[i, hit[i]] for i in M if S[i]["sog"] > 6]).round(),
)
for i in X:
    print(
        "  no dot:",
        S[i]["n"],
        S[i]["t"],
        S[i]["len"],
        "m",
        S[i]["sog"],
        "kn heard",
        round(S[i]["dt"], 1),
        "min",
        geo([S[i]["x"]], [S[i]["y"]])[0].round(3),
        "nearest",
        d[i].min().round(),
    )
print("unmatched", len(U), left)
for j in U:
    print(
        "  dot",
        geo([D[j, 0]], [D[j, 1]])[0].round(4),
        "z",
        D[j, 2].round(),
        "px",
        D[j, 3],
        "len",
        D[j, 4].round(),
        "shore",
        D[j, 6].round(),
        "also in",
        again(j),
    )
json.dump(
    dict(
        S=[
            {
                **{k: S[i][k] for k in ("m", "n", "t", "len", "d", "imo", "sog", "dt", "x", "y")},
                "dot": D[hit[i]].tolist() if i in hit else None,
            }
            for i in G
        ],
        U=[D[j].tolist() + [again(j)] for j in U],
        left=left,
    ),
    open(out, "w"),
    default=float,
)
