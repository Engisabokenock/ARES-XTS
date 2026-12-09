"""Live loop: the wire protocol to the gateway, the regime stream, the runner, the replay
gateway (parity tests) and the soak test."""

import os
import sys

# The live loop is single-threaded: OpenBLAS's per-thread buffers would only add memory
# (about 700 MB of committed memory on a 12-core Windows machine, against 65 MB). Only
# effective when numpy is not loaded yet (python -m ares.live.runner); an explicit
# setting in the environment wins.
if "numpy" not in sys.modules:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
