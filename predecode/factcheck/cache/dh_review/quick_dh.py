"""Small independent binary64 check. Run python -B -S quick_dh.py di-evidence-three.npz."""
import hashlib, math, struct, sys, zipfile
from pathlib import Path

path = Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest() == "40b256715c171fec2f982992ae62d3603e6fde12fb36485643765235c51cfb25"
n = 49152
with zipfile.ZipFile(path) as a:
    assert struct.unpack("<q", a.read("document.npy")[128:]) == (2013,)
    offers = struct.unpack("<3i", a.read("offered.npy")[128:])
    zq, zp, zk = (struct.unpack(f"<{m*n}f", a.read(key + ".npy")[128:])
                  for key, m in (("q", 1), ("p", 1), ("K", 3)))


def softmax(z):
    v = list(map(math.exp, z))
    norm = math.fsum(v)
    return [x / norm for x in v]


assert offers == tuple(sorted(range(n), key=lambda j: -zq[j])[:3]) == (282, 288, 346)
p, draft = softmax(zp), softmax(zq)
q = dict(zip(offers, softmax(zq[i] for i in offers)))
K = [softmax(zk[j:j+n]) for j in range(0, 3*n, n)]
R = [0.] * n
accepted = {}
for i, row in zip(offers, K):
    accepted[i] = min(q[i], row[i])
    R[i] += accepted[i]
    residual = [max(0., v - q.get(j, 0.)) for j, v in enumerate(row)]
    scale = (q[i] - accepted[i]) / math.fsum(residual)
    for j in range(n):
        R[j] += scale * residual[j]

assert abs(math.fsum(R) - 1.) < 1e-14 and min(R) >= 0.
mass = lambda row, indices: math.fsum(row[j] for j in indices)
tv = lambda u, v: math.fsum(abs(a-b) for a, b in zip(u, v)) / 2
h = [j for j in range(n) if R[j] >= K[0][j]]
assert max(mass(row, h) for row in [p, *K]) == mass(K[0], h)
assert abs(mass(R, h) - mass(K[0], h) - tv(R, K[0])) < 1e-14
print("R(S), p(S), K_i(S)", *(mass(row, offers) for row in [R, p, *K]))
print("acceptance", math.fsum(accepted.values()))
print("TV to p, TV to hull with/without p", tv(R, p), tv(R, K[0]))
print("minimum TV to p under any correction", math.fsum(max(0., a-p[i]) for i,a in accepted.items()))
print("TV lower bound if q were full softmax", math.fsum(
    max(0., min(draft[i], row[i]) - p[i]) for i,row in zip(offers, K)))
