"""Independent DH witness. Run python -B -S proof_dh.py di-evidence-three.npz [dh-medium.json.gz].
No model, NumPy, pickles, network, or floating-point exponentials. Stdlib only.
"""
import base64, gzip, hashlib, json, struct, sys, zipfile, zlib
from pathlib import Path

N = 49152
U = 1 << 224
ONE = (U, U)
ZERO = (0, 0)
sha = lambda b: hashlib.sha256(b).hexdigest()


def source(path):
    assert sha(path.read_bytes()) == "40b256715c171fec2f982992ae62d3603e6fde12fb36485643765235c51cfb25"
    with zipfile.ZipFile(path) as a:
        data = {n: a.read(n + ".npy") for n in ("document", "offered", "q", "p", "K")}
    for b in data.values():
        assert b[:10] == b"\x93NUMPY\x01\x00v\x00" and b"'fortran_order': False" in b[:128]
    assert struct.unpack("<q", data["document"][128:]) == (2013,)
    offers = struct.unpack("<3i", data["offered"][128:])
    for name in ("q", "p", "K"):
        assert b"'<f4'" in data[name][:128]
    b = data["K"][128:]
    assert len(b) == 12 * N
    raw = [data["q"][128:], data["p"][128:]] + [b[i:i + 4*N] for i in range(0, len(b), 4*N)]
    rows = [struct.unpack("<49152f", row) for row in raw]
    assert offers == tuple(sorted(range(N), key=lambda i: -rows[0][i])[:3]) == (282, 288, 346)
    return offers, rows, list(map(sha, raw))


def exp_minus(d):
    # Input d is an integer times 2**-149, as for every finite binary32.
    # Reduce to x = d * 2**-155 in [0,1]. For this x the normalized
    # alternating tail 1 - x/j + x²/(j(j+1)) - ... lies in [0,1].
    # Compute outward integer bounds on the nesting, then square six times.
    assert 0 <= d <= 1 << 155
    if not d:
        return ONE
    shift = (d & -d).bit_length() - 1
    d >>= shift
    L, H = 0, U
    for j in range(54, 0, -1):
        den = j << (155 - shift)
        L, H = U + (-d * H // den), U - (d * L // den)
    for _ in range(6):
        assert 0 <= L <= H <= U
        L, H = L * L // U, -(-H * H // U)
    return L, H


def total(v):
    a = b = 0
    for lo, hi in v:
        a += lo
        b += hi
    return a, b


def sub(a, b):
    return a[0] - b[1], a[1] - b[0]


def ratio(a, b, d):
    assert 0 <= a[0] <= a[1] and 0 <= b[0] <= b[1] and 0 < d[0] <= d[1]
    return a[0] * b[0] // d[1], -(-a[1] * b[1] // d[0])


def fixed(z):
    n, d = z.as_integer_ratio()
    assert (1 << 149) % d == 0
    return n * ((1 << 149) // d)


def weights(row):
    pivot = fixed(max(row))
    e = [exp_minus(pivot - fixed(v)) for v in row]
    denominator = total(e)
    probs = [ratio(t, ONE, denominator) for t in e]
    lo, hi = total(probs)
    assert lo <= U <= hi
    return probs, denominator


def fmt(x):
    # Both endpoints have the same 40 digits after the decimal point.
    lo, hi = x
    assert 0 <= lo <= hi and (hi - lo) * 10**50 < U
    scaled = lo * 10**40 // U
    assert scaled == hi * 10**40 // U
    return f"{scaled // 10**40}.{scaled % 10**40:040d}"


def event(row, s):
    return total(row[t] for t in s)


def positive(a, b, tie=None):
    e = []
    for j, (x, y) in enumerate(zip(a, b, strict=True)):
        if j == tie:
            assert x is y
        elif x[0] > y[1]:
            e.append(j)
        else:
            assert x[1] < y[0]
    return e


def audit(path, offers, rows, hashes, q, p, k, r, masks):
    d = json.loads(gzip.decompress(path.read_bytes()))
    (row,) = [t for t in d["runs"] if t["document"] == 2013]
    b = row["arms"]["base"]
    assert row["offered"] == list(offers) and row["draft_logits"] == [rows[0][i] for i in offers]
    assert hashes == [row["draft"]["hash"], row["step"]["hash"]] + b["hashes"]
    assert row["arms"]["aligned"]["hashes"] == [hashes[1]] * 3
    err = []

    def near(record, x):
        a, c = record.as_integer_ratio()
        # Tolerance covers the original binary64 calculations, not our intervals.
        worst = max(abs(a * U - c * z) for z in x)
        assert 10**14 * worst < c * U
        err.append(worst / (c * U))

    for j, t in enumerate(offers):
        near(row["q"][j], q[j])
        near(b["p"][j], p[t])
        for i in range(3):
            near(b["K"][i][j], k[i][t])
    for key, s in masks.items():
        ref = b["masks"][key]
        bits = zlib.decompress(base64.b64decode(ref["bits"]))
        assert sha(bits) == ref["digest"]
        assert s == [t for t in range(N) if (bits[t // 8] >> (t % 8)) & 1]
        assert len(s) == ref["size"]
        near(ref["p"], event(p, s))
        near(ref["R"], event(r, s))
        for i in range(3):
            near(ref["K"][i], event(k[i], s))
    near(b["acceptance"], event(r, offers))
    for key, label, y in (("tv", "serial", p), ("vs_greedy", "greedy", k[0]),
                          ("hull", "hull", k[0]), ("hullplus", "hullplus", k[0])):
        s = masks[label]
        near(b[key]["lower"] if key.startswith("hull") else b[key], sub(event(r, s), event(y, s)))
    print("DH cross-check: five logit hashes, three aligned hash records, five masks,",
          len(err), "numeric values. Max abs discrepancy <=", format(max(err), ".4g"))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    s, rows, hashes = source(Path(sys.argv[1]))
    print("document 2013, offer IDs", s)
    print("unshifted logits at these IDs, exact binary32 values in decimal")
    probs = []
    for name, row in zip(("qfull", "p", "K282", "K288", "K346"), rows, strict=True):
        print(name, *(format(row[t], ".149f").rstrip("0").rstrip(".") for t in s))
        v, z = weights(row)
        print("  shifted softmax denominator", fmt(z))
        print("  three probabilities", *(fmt(v[t]) for t in s))
        print("  on S", fmt(event(v, s)))
        probs.append(v)
    q_raw, p, *k = probs
    q, d = weights([rows[0][i] for i in s])
    print("q restricted to S", *(fmt(x) for x in q))
    # For either possible rejection the entire positive residual is outside S.
    assert all(q[j][0] > k[i][t][1] for i in (0, 1) for j, t in enumerate(s))
    assert q[2][1] < k[2][s[2]][0]
    a = (k[0][s[0]], k[1][s[1]], q[2])
    print("accepted per offer", *(fmt(x) for x in a))
    print("accepted and R(S)", fmt(total(a)))
    den = [sub(ONE, event(row, s)) for row in k[:2]]
    rej = [sub(q[j], a[j]) for j in (0, 1)]
    # Compute R directly from two truncated distributions and three point masses.
    r = [None] * N
    for i, t in enumerate(s):
        r[t] = a[i]
    for t in range(N):
        if r[t] is None:
            r[t] = total(ratio(rej[i], k[i][t], den[i]) for i in (0, 1))
    lo, hi = total(r)
    assert lo <= U <= hi and (hi - lo) * 10**50 < U
    assert a[0][0] > p[s[0]][1] and a[1][0] > p[s[1]][1] and a[2][1] < p[s[2]][0]
    assert all(a[j][0] > k[0][s[j]][1] for j in (1, 2))
    assert all(event(row, s)[1] < event(k[0], s)[0] for row in (p, *k[1:]))
    print("all corrections: exact minimum TV to p", fmt(sub(total(a[:2]), event(p, s[:2]))))
    print("all corrections: exact minimum TV to either hull", fmt(sub(total(a), event(k[0], s))))
    # Separate diagnostic using the untruncated draft. All other branches
    # are unknown and can only increase the mass of the first two offers.
    assert p[s[0]][1] < q_raw[s[0]][0] and q_raw[s[0]][1] < a[0][0]
    assert p[s[1]][1] < a[1][0] and a[1][1] < q_raw[s[1]][0]
    print("full draft: TV lower bound via first offer", fmt(sub(q_raw[s[0]], p[s[0]])))
    print("full draft: TV lower bound via first two offers",
          fmt(sub(total([q_raw[s[0]], a[1]]), event(p, s[:2]))))
    serial = positive(r, p)
    greedy = positive(r, k[0], tie=s[0])
    hull = sorted(greedy + [s[0]])
    assert all(event(row, hull)[1] < event(k[0], hull)[0] for row in (p, *k[1:]))
    print("standard correction: TV to p", fmt(sub(event(r, serial), event(p, serial))))
    print("standard correction: exact TV to either hull", fmt(sub(event(r, hull), event(k[0], hull))))
    print("standard correction: hull event size", len(hull))
    print("hull event masses R, p, K282, K288, K346", *(fmt(event(y, hull)) for y in [r, p, *k]))
    print("standard correction: S excess over p", fmt(sub(total(a), event(p, s))))
    if len(sys.argv) > 2:
        masks = dict(greedy=greedy, hull=hull, hullplus=hull, outside=[t for t in range(N) if t not in s], serial=serial)
        audit(Path(sys.argv[2]), s, rows, hashes, q, p, k, r, masks)


if __name__ == "__main__":
    main()
