"""Experimental protocol (E0 ... E9).  Numerical libraries are restricted to one thread per
process: parallelism is obtained by running several worker processes (see common.run_tasks)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
