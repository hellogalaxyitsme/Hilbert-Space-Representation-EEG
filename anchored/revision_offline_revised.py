"""Run revision_offline.main on the representative-layer measurements of revision_gpu.py.

Inputs: analyses.load_anchored -> revision_restats.load_revised (six seeds for every configuration, SEED-IV
shuffled-label networks included). Label-control analyses use all four tasks.
Outputs: results/revision_revised/offline.json and outputs/revision_revised/*.csv.

    python anchored/revision_offline_revised.py
"""

import sys

import analyses as A
import revision_offline as O
import revision_restats as R

if __name__ == "__main__":
    A.load_anchored = R.load_revised
    A.LABELLED_TASKS = list(A.TASKS)
    O.OUT_JSON = A.RES / "revision_revised"
    O.OUT_CSV = A.ROOT / "outputs" / "revision_revised"
    sys.argv = [sys.argv[0]]
    O.main()
