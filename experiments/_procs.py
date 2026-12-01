"""Default number of worker processes: one per usable core, at most one per GB of memory,
one core left for the system.  Container limits (cgroup v2) are respected, so the value is
also right inside a workspace that sees all cores of its host.  CMPB_PROCS overrides it."""
import os


def usable_cores():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max" and int(period) > 0:
            n = max(1, min(n, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def usable_memory_gb():
    gb = 0.0
    try:
        with open("/proc/meminfo") as f:
            gb = int(f.readline().split()[1]) / 2.0 ** 20
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        if lim != "max":
            gb = min(gb, int(lim) / 2.0 ** 30)
    except (OSError, ValueError):
        pass
    return gb


def default_procs():
    env = os.environ.get("CMPB_PROCS", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    n, gb = usable_cores(), usable_memory_gb()
    if gb >= 1:
        n = min(n, int(gb))
    if n > 2:
        n -= 1
    return max(1, min(n, 64))
