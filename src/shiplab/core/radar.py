"""Find ships in one Sentinel-1 image and match them with broadcasts.
detect:  radar.py detect vh.tiff [vv.tiff] land.json out.npz
match:   radar.py match ..."""

import sys, json, pathlib, numpy as np, rasterio
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import transform_geom, transform
from scipy import ndimage as nd
from scipy.interpolate import CloughTocher2DInterpolator
import cv2

BAND = 2.5  # this many times brighter than the image's usual sea counts as interference
RES = 20
X0, X1, Y0, Y1 = 108000, 740000, 6503000, 6793000  # Gulf of Finland and the sea west of it to Åland, UTM 35N
W, H = (X1 - X0) // RES, (Y1 - Y0) // RES
WIDE = False


def setup(f):
    """Wide-swath images have 40 m pixels instead of 10 m, so they are searched on a coarser grid."""
    global RES, W, H, WIDE
    with rasterio.open(f) as d:
        WIDE = d.width < 15000
    RES = 40 if WIDE else 20
    W, H = (X1 - X0) // RES, (Y1 - Y0) // RES


def fit(f):
    """UTM to image row/column, interpolated smoothly between the image's own tie points."""
    with rasterio.open(f) as d:
        g, c = d.gcps
        h, w = d.shape
    x, y = transform(c, "EPSG:32635", [p.x for p in g], [p.y for p in g])
    rc = np.array([[p.row, p.col] for p in g], float)
    to = CloughTocher2DInterpolator(np.c_[x, y], rc, rescale=True)
    to.ties = np.c_[x, y], rc
    return to, h, w


def beyond(to):
    """Carries the fit a little past the outermost tie points, or up to 1 km along the image's border is lost."""
    p, v = to.ties

    def terms(x, y):
        a = (np.asarray(x) - X0) / (X1 - X0) * 2 - 1
        b = (np.asarray(y) - Y0) / (Y1 - Y0) * 2 - 1
        return np.stack([a**i * b**j for i in range(5) for j in range(5 - i)], -1)

    k = np.linalg.lstsq(terms(p[:, 0], p[:, 1]), v, rcond=None)[0]

    def extended(x, y):
        rc = to(x, y)
        return np.where(np.isnan(rc), terms(x, y) @ k, rc)

    return extended


def load(f):
    to, h, w = fit(f)
    to = beyond(to)
    with rasterio.open(f) as d:
        q = 1 if WIDE else 2
        im = d.read(1, out_shape=(h // q, w // q), resampling=Resampling.average)
    out = np.zeros((H, W), "uint16")
    gx = X0 + np.arange(0, W + 50, 50) * RES
    for r in range(0, H, 1000):
        n = min(1000, H - r)
        gy = Y1 - (r + np.arange(0, n + 50, 50)) * RES
        rc = np.nan_to_num(to(*np.meshgrid(gx, gy)), nan=-1e5) / q
        jj, ii = np.meshgrid((np.arange(W) + 0.5) / 50, (np.arange(n) + 0.5) / 50)
        jj = jj.astype("f4")
        ii = ii.astype("f4")
        z = lambda k: (
            cv2.remap(rc[..., k].astype("f4"), jj, ii, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            - 0.5
        )
        out[r : r + n] = cv2.remap(im, z(1), z(0), cv2.INTER_LINEAR)
    return out


def shore(f):
    """Distance to land in metres, on a 100 m grid."""
    m = rasterize(
        [transform_geom("EPSG:4326", "EPSG:32635", json.load(open(f)))],
        ((Y1 - Y0) // 100, (X1 - X0) // 100),
        transform=from_origin(X0, Y1, 100, 100),
        fill=0,
        default_value=1,
        dtype="uint8",
        all_touched=True,
    )
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) * 100


def band(vh, sea):
    """Local sea brightness against the whole image's, on a grid of 16 cells. Radio interference shows as wide bright bands."""
    n = 16
    h, w = vh.shape[0] // n, vh.shape[1] // n
    v = vh[: h * n, : w * n].reshape(h, n, w, n).transpose(0, 2, 1, 3).reshape(h, w, -1)
    s = sea[: h * n, : w * n].reshape(h, n, w, n).transpose(0, 2, 1, 3).reshape(h, w, -1) & (v > 0)
    ok = s.mean(-1) > 0.7
    m = np.median(v, -1).astype("f4")
    G = np.median(m[ok]) if ok.any() else 1.0
    r = np.where(ok, m / G, 0).astype("f4")
    a = cv2.blur(r, (5, 5))
    c = cv2.blur(ok.astype("f4"), (5, 5))
    r = np.where(c > 0.2, a / np.maximum(c, 0.01), 1).astype("f4")
    return cv2.resize(r, (vh.shape[1], vh.shape[0]), interpolation=cv2.INTER_LINEAR), ok


def detect(vh, sea, k=6.5, local=None):
    out = []
    for r in range(0, H, 2000):
        a, b = max(r - 60, 0), min(r + 2060, H)
        d = strip(vh[a:b], sea[a:b], k, a, None if local is None else local[a:b])
        row = (Y1 - d[:, 1]) / RES
        out.append(d[(row >= r) & (row < r + 2000)])
    return np.concatenate(out)


def strip(vh, sea, k, top, local=None):
    """Dots much brighter than the sea in a ring around them."""
    ok = (vh > 0) & sea
    if ok.sum() < 1000:
        return np.zeros((0, 6))
    a = np.where(ok, vh, 0).astype("float32")
    big = lambda z, n: cv2.blur(z.astype("f4"), (n, n), borderType=cv2.BORDER_CONSTANT)
    clip = np.minimum(
        a,
        np.where(
            ok,
            np.median(a[ok][::50])
            * 4
            * (1 if local is None else np.where(local > BAND, local, np.clip(local, 0.3, 1))),
            0,
        ),
    ).astype(
        "float32"
    )  # the limit follows the local sea, or calm water full of ships hides some of them; ships must not raise their own background
    I = 11 if WIDE else 21  # inner window, a bit over 400 m
    n = big(ok, 61) * 3721
    n0 = big(ok, I) * I * I
    s = big(clip, 61) * 3721 - big(clip, I) * I * I
    q = big(clip**2, 61) * 3721 - big(clip**2, I) * I * I
    c = np.maximum(n - n0, 1)
    mu = s / c
    sd = np.sqrt(np.maximum(q / c - mu**2, 1))
    z = np.where(ok & (c > 300), (a - mu) / sd, 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats((z > k).astype("uint8"), connectivity=8)
    R = []
    for i in range(1, n):
        c0, r0, w, h, sz = st[i]
        if not 2 <= sz < 900:
            continue
        o = np.s_[r0 : r0 + h, c0 : c0 + w]
        m = lab[o] == i
        v = a[o] * m
        t = v.sum()
        cy = (v.sum(1) * np.arange(h)).sum() / t + r0
        cx = (v.sum(0) * np.arange(w)).sum() / t + c0
        R.append(
            (
                X0 + (cx + 0.5) * RES,
                Y1 - (top + cy + 0.5) * RES,
                z[o][m].max(),
                sz,
                np.hypot(w, h) * RES,
                v.max(),
            )
        )
    return np.array(R).reshape(-1, 6)


if __name__ == "__main__":
    vhf, landf, out = sys.argv[1:4]
    import time

    t = time.time()
    setup(vhf)
    vh = load(vhf)
    print("warp", round(time.time() - t), "s", flush=True)
    dist = shore(landf)
    big = cv2.resize((dist > 250).astype("uint8"), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    L, ok = band(vh, big)
    bad = float((cv2.resize(L, (ok.shape[1], ok.shape[0]))[ok] > BAND).mean()) if ok.any() else 0.0
    D = detect(vh, big, local=L)
    other = 0
    if (
        len(sys.argv) > 4 and bad > 0.005
    ):  # the other polarisation is usually much cleaner, so use it inside the bands
        from shiplab.images import save

        f = save(sys.argv[4], vhf + ".b")
        v2 = load(f)
        L2, _ = band(v2, big)
        E = detect(v2, big, local=L2)
        at = lambda Q: L[((Y1 - Q[:, 1]) / RES).astype(int), ((Q[:, 0] - X0) / RES).astype(int)] > BAND
        n = int(at(D).sum())
        E = E[at(E)]
        other = len(E)
        D = np.concatenate([D[~at(D)], E])
        print("bands: ", n, "dots replaced by", len(E), "from the other polarisation")
    print("interference over", round(bad * 100, 1), "% of the sea")
    r = ((Y1 - D[:, 1]) / RES).astype(int)
    c = ((D[:, 0] - X0) / RES).astype(int)
    np.savez(
        out, D=np.c_[D, dist[r * RES // 100, c * RES // 100], np.arange(len(D)) >= len(D) - other], bad=bad
    )
    print(out, len(D), "dots", round(float((vh > 0).mean()), 2), "of area covered")
