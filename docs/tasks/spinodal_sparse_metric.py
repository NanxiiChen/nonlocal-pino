"""Sparse evaluation of the original input-only stable CH residual metric."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, splu

from docs.tasks.spinodal_direct_solve import graph, max_abs, read_fields, read_json


class SparseStableMetric:
    """Reuse the dense metric's spectral definition with a deflated sparse solve."""

    def __init__(self, A, volumes, initial, physics):
        self.root = np.sqrt(volumes)
        mobility, beta, eps, T = (physics[key] for key in ("mobility","beta","epsilon","terminal_time"))
        curvature = beta*(3*(volumes @ initial / volumes.sum())**2-1)
        S = (sparse.diags(self.root)@A@sparse.diags(1/self.root)).tocsc()
        if max_abs((S-S.T).data) > 1e-8:
            raise ValueError("Stable residual metric requires a volume-self-adjoint graph")
        n = S.shape[0]
        if n<66:
            raise ValueError("This large-graph implementation requires at least 66 nodes")
        low, U = eigsh(S,k=32,sigma=-.01,which="LM",tol=1e-10,
                       v0=np.sin(.73*np.arange(n))+np.cos(.42*np.arange(n)))
        if low[0] < -1e-8 or low[-1] <= max(0.,-curvature/eps**2):
            raise ValueError("Qualified eigenspace does not cover all growing modes")
        rates = mobility*low*(eps**2*low+curvature)
        self.growing = np.asfortranarray(U[:,(rates < 0) & (low > 1e-8)])
        self.minimum_pole_separation = float(np.min(np.abs(1+T*rates)))
        if self.minimum_pole_separation < 1e-7:
            raise ValueError(f"Sparse rational extension too close to a pole: {self.minimum_pole_separation}")
        B = (sparse.eye(n)+T*mobility*(eps**2*(S@S)+curvature*S)).tocsc()
        self.factor = splu(B,permc_spec="MMD_AT_PLUS_A")
        self.nonzeros = self.factor.nnz

    def apply(self, rhs, transpose=False):
        """Apply to columns; input and output use Euclidean-coordinate adjoints."""
        if rhs.ndim!=2 or rhs.shape[0]!=len(self.root):
            raise ValueError("Residual matrix must have one row per physical node")
        diagonal = self.root[:,None] if not transpose else 1/self.root[:,None]
        weighted = diagonal*rhs
        low = self.growing@(self.growing.T@weighted)
        values = self.factor.solve(weighted-low)
        high = values-self.growing@(self.growing.T@values)
        return (high+low)/diagonal


def audit(args):
    from examples.confined_ch2d.operator_metrics import linear_stable_resolvent

    data = read_fields(args.trajectory,("points","volumes","holes","neighbors","coefficients","phi"))
    manifest = read_json(args.trajectory.parents[1]/"manifest.json")
    p = manifest["specification"]["physical"]
    delta = manifest["specification"]["nl"]["delta"]
    A,_,_ = graph(data["points"],data["volumes"],data["holes"],delta,True)
    begin = time.perf_counter()
    sparse_metric = SparseStableMetric(A,data["volumes"],data["phi"][0],p)
    sparse_setup = time.perf_counter()-begin
    begin = time.perf_counter()
    dense,_ = linear_stable_resolvent(data["volumes"],data["neighbors"],data["coefficients"],
                                     data["phi"][0],p["beta"],p["epsilon"],p["mobility"],p["terminal_time"])
    dense_setup = time.perf_counter()-begin
    rng = np.random.default_rng(420)
    n = len(data["points"])
    rhs = rng.normal(size=(n,16))
    rhs[:,0] = 1.
    rhs[:,1:6] = data["phi"].T
    rhs[:,6:11] = (A@A)@data["phi"].T
    actions = {}
    for transpose in (False,True):
        expected = (dense.T if transpose else dense)@rhs
        received = sparse_metric.apply(rhs,transpose)
        relative = float(np.linalg.norm(received-expected)/np.linalg.norm(expected))
        if relative > 1e-7:
            raise ValueError(f"Sparse action does not reproduce the dense metric: {relative}")
        actions[str(transpose)]=relative
    a,b = rng.normal(size=(2,n,16))
    np.testing.assert_allclose(np.sum(sparse_metric.apply(a)*b),np.sum(a*sparse_metric.apply(b,True)),
                               atol=2e-9,rtol=1e-9)
    result = dict(status="passed",reference=str(args.trajectory),actions=actions,
                  sparse_setup=sparse_setup,dense_setup=dense_setup,
                  growing_modes=sparse_metric.growing.shape[-1],factor_nonzeros=sparse_metric.nonzeros,
                  minimum_pole_separation=sparse_metric.minimum_pole_separation)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args())
