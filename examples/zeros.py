"""Intentionally inaccurate smoke control for fs-09."""
import sys

import numpy as np

np.savez(sys.argv[2], **{f"E_{i}_Hz": np.zeros((5, 31)) for i in (1, 2, 3)})
