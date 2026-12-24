# qeml-code

Analysis code for

> T. Hayata, *Drift and cross-device transfer of a quantum feature map on two 156-qubit processors*.

The scripts reproduce the numerical results, tables and data figures (Figs. 2-7, S1, S2) of the
manuscript and its Supplemental Material from the published measurement data, with the exception
noted under Reproducibility. Fig. 1 is a schematic. No quantum hardware access is needed.

## Data

The measured data are on Zenodo: [doi:10.5281/zenodo.25555448](https://doi.org/10.5281/zenodo.25555448).

Download these files into one directory:

| File | Contents |
|---|---|
| `seven_step_{kawasaki,kobe}.npz` | seven-step data: image ID, label, acquisition time, ⟨Z⟩ of 156 qubits and 420 ⟨ZZ⟩, for 20 circuits per image |
| `zero_step_{kawasaki,kobe}.npz` | zero-step ⟨Z⟩ of the 98 data qubits for all 70,000 images |
| `circuit.npz` | kick angles, data qubits, coupling edges, ZZ pairs |

Then build the 14×14 input images from MNIST in the same directory:

```bash
python scripts/make_pixels.py /path/to/mnist   # writes pixels.npz
```

## Install

```bash
pip install -r requirements.txt
pip install -e .                  # installs the shared package `qdt`
export QEML_DATA=/path/to/data    # Zenodo files + pixels.npz
export QEML_RESULTS=./results     # optional (default ./results)
export QEML_FIGURES=./results/figures   # optional
```

Tested with Python 3.11, NumPy 1.26, PyTorch 2.6 (CPU and Apple MPS), scikit-learn 1.2.

`./run_all.sh` runs everything in sequence.
Each script can also be run on its own.

## Flagged qubits

Some qubits varied little beyond shot noise in part of a campaign (SM Sec. S2). They are listed
in `qdt/config.py`. `scripts/noise_only_qubits.py` applies the criterion to the measured data;
on Kawasaki, qubits 12 and 19 are flagged in addition (see `qdt/config.py`).

Cross-device transfer (Fig. 4, SM Tables S2, S3) removes the flagged qubits. All other results use
all 156 qubits, apart from the "Excluded" column of SM Table S1 and the excluded-qubit
cross-device correlation in SM Sec. S7. `run_all.sh` runs these with `QEML_EXCLUDE=1`, which
writes to `$QEML_RESULTS/excluded/`. With
exclusion, the ⟨Z⟩ of a flagged qubit is set to zero for every image and circuit (single-device
analyses: that device's set; cross-device analyses: the union of both sets).

## Script → manuscript map

Scripts are in `scripts/`. Results go below `$QEML_RESULTS/<subdir>/`.

| Script | Manuscript item | Output |
|---|---|---|
| `learning_curve.py DEVICE FEATURE` | Fig. 2, Table I, SM Sec. S1 (incl. ZZ features) | `learning_curve/lc_*.json` |
| `hidden_width.py DEVICE H` | Fig. S1 | `learning_curve/hidden_*.json` |
| `circuits_per_image.py DEVICE [H]` | Fig. S2 (H: hidden width, default 64) | `learning_curve/circuits_per_image_*.json` |
| `linear_controls.py` | SM Sec. S1, linear readout controls | `linear/linear_controls.json` |
| `time_drift.py [BATCH]` | Fig. 3, Table S1 (with `QEML_EXCLUDE=1` for "Excluded"); BATCH: centering batch, default 500 | `time_drift/*.json` |
| `transfer_native.py` | Fig. 4 dashed lines, Table S2 (training on the full labeled target set) | `transfer/transfer_native.json` |
| `transfer_labeled.py [STEPS] [K,...]` | Fig. 4, Tables S2, S3: fine-tuning, joint training, target only; k = 50, 100, 200 labeled images per digit from the first target measurements, which also give the target statistics; STEPS 300/1000: step check | `[excluded/]transfer/transfer_fewlabel_first*.json` |
| `transfer_unlabeled.py [cheap\|all] [K,...]` | Fig. 4, Tables S1, S2: target centering and scaling, source scale and capped ratio, hidden alignment, CDAN with the same target measurements; without `QEML_EXCLUDE`: all-qubit columns and Table S1 (incl. exclusion at evaluation only) | `[excluded/]transfer/transfer_unlabeled_n_first*.json` |
| `transfer_zero_step.py` | SM Sec. S3: zero-step transfer | `transfer/transfer_zero_step.json` |
| `nonlocal_structure.py [OFFSET] [AMP]` | Figs. 5, 6, Table S4; AMP: amplitude threshold, default 0.1 | `structure/nonlocal_structure_off*.json` |
| `device_nonlocal_split.py [OFFSET] [AMP]` | Fig. 7(b), Table S6 | `structure/device_nonlocal_split_off*.json` |
| `nondata_deep.py` | Fig. 7(a), Table S5 | `nondata/nondata_deep.json` |
| `beyond_encoding.py` | SM Sec. S5 (phase-pixel gain) | `beyond_encoding/beyond_encoding_all.json` |
| `noise_only_qubits.py` | Sec. IV A, SM Sec. S2, flagged qubits | printed |
| `sensitivity_checks.py` | SM Secs. S2-S4, S7: threshold, step and batch-size checks | printed |
| `make_pixels.py` | input images | `pixels.npz` |

Notes on the table:

- **OFFSET** shifts every random-split seed: 0 is the paper's split. Offsets 1–4 give the
  repeated splits quoted in Sec. V (mean ± s.d. over the five splits).
- **Figure scripts** are in `figures/` and read only the results above:

  | Figure script | Writes |
  |---|---|
  | `fig2_learning.py` | `learning.pdf` |
  | `fig3_drift.py` | `drift.pdf` |
  | `fig4_transfer.py` | `transfer.pdf` |
  | `fig5_7_structure.py` | `response_groups.pdf`, `response_retrieval.pdf`, `nondata_device.pdf` |
  | `figS_hidden_width.py` | `hidden_width.pdf` |
  | `figS_circuits_per_image.py` | `nreal.pdf` |

## Reproducibility

- All models and data splits are seeded.
- Results agree with the manuscript to the stated precision on the same hardware. Accuracies
  can differ by a few tenths of a percentage point across PyTorch versions and devices
  (CPU / MPS / CUDA).
- One statement in the Supplemental Material relies on IBM calibration records, which are not
  part of the published data: the couplers flagged in the calibration data.

## License

MIT (see `LICENSE`).
