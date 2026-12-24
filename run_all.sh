#!/usr/bin/env bash
# Runs every analysis behind the manuscript, then the figures, sequentially.
# Requires QEML_DATA (Zenodo files + pixels.npz).  Results go to QEML_RESULTS (default ./results).
set -euo pipefail
cd "$(dirname "$0")"
S=scripts
py() { python "$@"; }

py $S/noise_only_qubits.py
for d in kawasaki kobe; do
  for f in T7 T7ZZ T7ZZnn zero exact_zero pixels; do py $S/learning_curve.py $d $f; done
  for h in 1 2 4 8 16 32 48 64 96 128; do py $S/hidden_width.py $d $h; done
  py $S/circuits_per_image.py $d
done
py $S/linear_controls.py
py $S/time_drift.py
# Transfer (Fig. 4, Table S2): flagged qubits excluded
QEML_EXCLUDE=1 py $S/transfer_native.py
QEML_EXCLUDE=1 py $S/transfer_labeled.py
QEML_EXCLUDE=1 py $S/transfer_unlabeled.py all
# Transfer with all qubits (Table S2 last columns, Table S1)
py $S/transfer_native.py
py $S/transfer_labeled.py 500 100
py $S/transfer_unlabeled.py all 100
py $S/transfer_zero_step.py
for off in 0 1 2 3 4; do
  py $S/nonlocal_structure.py $off
  py $S/device_nonlocal_split.py $off
done
py $S/nondata_deep.py
py $S/beyond_encoding.py
# Sensitivity checks (SM Secs. S2-S4, S7; Fig. 3 batch size)
for st in 300 1000; do QEML_EXCLUDE=1 py $S/transfer_labeled.py $st; done
for a in 0.05 0.2; do py $S/nonlocal_structure.py 0 $a; py $S/device_nonlocal_split.py 0 $a; done
for b in 250 1000; do py $S/time_drift.py $b; done
# Results without the flagged qubits (SM Table S1 "Excluded" column; SM Sec. S7)
QEML_EXCLUDE=1 py $S/time_drift.py

QEML_EXCLUDE=1 py $S/device_nonlocal_split.py 0   # SM Sec. S7, flagged qubits excluded
for f in figures/*.py; do py $f; done
py $S/sensitivity_checks.py
