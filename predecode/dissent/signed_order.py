"""One E5 correlation packet estimates relative signs. A second estimates order.

Treat the first local channel as positive unless its actual polarity is supplied.
Without that extra bit, (observed * relative_sign)[..., order] is determined up to
a global negation. Supplying the bit does not fix a wrong estimated pattern.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from polar_order import relative_polarity, canonical, signs, local_search


def packet(path):
    raw = Path(path).read_bytes()
    if len(raw) != 147840:
        raise ValueError("Expected 147840 bytes, a lower 384x384 correlation triangle in little-endian F16")
    vals = np.frombuffer(raw, '<f2')
    i, j = np.tril_indices(384)
    K = np.empty((384, 384), dtype='f')
    K[i, j] = K[j, i] = vals
    if not (np.isfinite(K).all() and np.allclose(K.diagonal(), 1.) and np.max(np.abs(K)) <= 1.):
        raise ValueError("Invalid binary16 correlation coefficients")
    return K


def estimate(K, method="l1"):
    if method == "l1":
        trial = relative_polarity(K)
        return trial['l1'], {k:float(trial[k]) for k in ('objective','gap','operator_radius')}
    eigenspace = np.linalg.eigh(K.astype('d'))[1][:,:3]
    if method == "local":
        return local_search(eigenspace), {}
    if method == "first":
        return canonical(signs(eigenspace[:,0])), {}
    raise ValueError("Unknown estimator")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Signed local triangle in F16")
    parser.add_argument("output",type=Path,help="New NPZ file, never overwritten")
    parser.add_argument("--method",choices=("l1","local","first"),default="l1")
    parser.add_argument("--reference",type=Path,help="Optional ordinary F16 triangle for matching the order")
    parser.add_argument("--first-sign",choices=(-1,1),type=int,help="True sign before correction of the first local index")
    args = parser.parse_args()
    target = packet(args.input)
    relative, details = estimate(target, args.method)
    arr = dict(relative_sign=relative)
    details.update(method=args.method,ambiguous_global_sign=args.first_sign is None)
    if args.first_sign is not None:
        arr["sign"] = relative * args.first_sign
    if args.reference is not None:
        from moment_order import align
        answer = align(packet(args.reference), target*relative[:,None]*relative[None,:])
        arr["order"] = answer.pop("order")
        details.update(answer)
    with args.output.open("xb") as stream:
        np.savez(stream, **arr, **details)
    print(json.dumps(details,indent=2))
    if args.first_sign is None:
        print("Absolute sign undetermined. Both global orientations give the same input.")
    if not details.get("passes_assignment", True):
        print("The order failed its assignment check.")


if __name__ == "__main__":
    main()
