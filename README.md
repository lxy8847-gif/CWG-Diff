# CWG-Diff

**Full-Polarimetric SAR Covariance Matrix Reconstruction via Complex Wishart Likelihood-Guided Conditional Diffusion**

CWG-Diff reconstructs a 3 × 3 complex Hermitian covariance matrix from a single-, dual- or compact-polarimetric observation. One conditional U-Net supports **SP-HH, SP-VV, DP-HH/HV, DP-HV/VV, DP-HH/VV and CP-RH**.

## Quick start

Use Python 3.10+ with a PyTorch build for your CPU or GPU. Run these commands from the repository root. Both examples work offline after installation, with no additional sensor products.

```bash
python -m pip install -r requirements.txt
python test.py
python train.py
```

You can run either script first.

| Command             | What it runs                                                                                                                    | Where to look                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `python test.py`  | Reconstructs the example from a simulated CP-RH observation with the included model, one trajectory and all 1,000 reverse steps | `outputs/demo/test/pauli_comparison.png` and `mean_c3.npy` |
| `python train.py` | Starts from scratch and performs one optimizer update across all six modes on the same image                                    | `outputs/demo/train/last.pt`                                 |

The comparison shows the reference on the left and the reconstruction on the right. The two examples verify the pipeline. The example comes from the training split, so its metrics cannot measure generalization. A training run never overwrites the bundled weights.

```bash
python test.py --check
python train.py --check
python test.py --mode SP-HH --device cpu --output outputs/demo/sp_hh
```

Use `--check` to validate inputs without training or sampling. The default device is CUDA if available. Relative paths resolve from the repository root.

## Repository layout

```text
CWG-Diff/
├── train.py             # training entry point
├── test.py              # reconstruction and evaluation entry point
├── configs/             # training and sensor-specific YAML files
├── cwg_diff/            # data loaders, models, physics, sampling and metrics
├── datasets/sample.tif  # one full-polarimetric covariance image
├── manifests/           # scene names and fixed evaluation coordinates
├── weights/             # selected inference checkpoint
├── tests/               # unit tests and CLI checks
└── requirements.txt
```

## Example image

[The example](datasets/sample.tif) is one 64 × 64 crop from NASA/JPL UAVSAR scene `Rosamd_17017_18044_005_180814_L090_CX_01` (row 5472, column 3040, zero-based). It stores the covariance matrix in the basis `[HH, sqrt(2) HV, VV]`. Its nine float32 TIFF planes are ordered as follows.

```text
C11, C22, C33, Re(C12), Im(C12), Re(C13), Im(C13), Re(C23), Im(C23)
```

The lower triangle is recovered by conjugation. Use `--image path/to/image.tif` for an image in the same format. The reader also accepts a complex NumPy array of shape `[1,H,W,3,3]` in a .npy file or under the key `c3` in a .npz file. Use dimensions divisible by eight. An RGB preview alone does not contain the complex correlations.

## Full data runs

Prepare the data listed below before selecting a dataset. The UAVSAR evaluation uses six modes, 1,000 reverse steps and 16 trajectories per patch. Use the third command to restrict the evaluation to one candidate and one trajectory.

```bash
python train.py --dataset uavsar
python test.py --dataset uavsar
python test.py --dataset uavsar --mode SP-HH --limit 1 --samples 1
python test.py --dataset airsar
python test.py --dataset nisar
python test.py --dataset uavsar --weights outputs/train/best.pt --output outputs/retrained
```

Specifying `--config`, `--data-root` or a training `--resume` path also selects the full data workflow. Use `--help` for all options.

## Pretrained model

[weights/cwg_diff.pt](weights/cwg_diff.pt) contains the shared model selected at update 95,000 by the original six-mode validation ranking (NMSE, PSNR, SSIM and AIRM-MD). The file includes training-derived normalization, physical clipping bounds and metric constants. It excludes optimizer, scaler and random generator states. Use it for evaluation only.

Training and evaluation use the same UOCD encoder. Per-mode standardization and clipping apply only to the first ten scale–shape channels. The nine row-space projector channels pass through unchanged. The sampler uses the observation operator directly in the complex Wishart correction.

The bundled checkpoint was trained with all 19 channels standardized. Loading it here applies the current preprocessing, so predictions may differ from the original evaluation. For matched training and inference, use a checkpoint trained with the current encoder.

SHA-256: `fe977ce6fd7cee1b0a50ea70fc0dd21a23931460152ad31c40d4b6d4e18c5627`

## Data layout

Full sensor products and cached observations are external to the repository. Provide only the dataset needed for a given command. Set `--data-root /path/to/datasets` to use a custom root. The manifests are relative to that directory.

```text
datasets/
  UAVSAR/<scene-id>/       one .ann and the six referenced MLC components
  AIRSAR/cm3253/           L-band compressed Stokes product (*_l.dat)
  NISAR/pairs/             paired measured tensors such as 0054.pt
```

- **UAVSAR.** Use [NASA/JPL UAVSAR Data Search](https://uavsar.jpl.nasa.gov/cgi-bin/data.pl) to find the multilook complex (MLC) products listed in the [training](manifests/train.txt), [validation](manifests/validation.txt) and [test](manifests/test.txt) manifests. The reader uses HHHH, HVHV, VVVV, HHHV, HHVV and HVVV. Fixed coordinates are in the JSON manifests. Training uses 10 scenes and validation uses 64 patches from two other scenes. The test protocol applies a shared reference median SNR threshold of 0 dB, leaving 147 of 192 candidate patches for the supplied split.
- **AIRSAR.** Consult the [NASA/JPL AIRSAR mission archive](https://airsar.jpl.nasa.gov/cgi-bin/internet.plex) for flight details and data requests. This study uses the L-band compressed Stokes product for scene `cm3253`. The six-mode evaluation uses 64 fixed patches. Both UAVSAR and AIRSAR use simulated low-dimensional Wishart observations with four looks and noise power 0.01. Without the original cached observations, seeded draws are generated locally. Exact draws may depend on the device.
- **NISAR.** Follow the [ASF NISAR GCOV guide](https://nisar-docs.asf.alaska.edu/gcov/) to locate Level-2 geocoded polarimetric covariance products. The five SP/DP modes use measured Frequency A covariance terms. Prepare the paired `.pt` files locally from the source products. Supply one trusted tensor file per index in [nisar.yaml](configs/nisar.yaml), named with four digits. Each file stores a dictionary with `reference` of shape `[1,64,64,3,3]` and `observations`, a dictionary keyed by mode with tensors of shape `[1,64,64,m,m]`. Use complex64 and the reference basis `[HH, sqrt(2) HV, VV]`. Measured observations use the original channel powers and cross terms, without extra scaling or simulated noise. Missing files stop the run.

On a machine with an existing data installation, an ignored `local.json` can set `data_root`, `uavsar_cache`, `airsar_cache` and `nisar_pairs`. Passing `--data-root` bypasses local overrides.

## Training and outputs

- [train.yaml](configs/train.yaml) uses 64 × 64 patches, six equal-weight mode batches per update and 95,000 updates. The original search budget was 125,000. Use `python train.py --dataset uavsar --steps 125000` to change the budget.
- A new run writes to `outputs/train/`. The exported `best.pt` follows minimum validation velocity loss. This differs from the multi-metric ranking used to select the bundled weights. Full run checkpoints can be resumed with `python train.py --resume outputs/train/best.pt --steps 125000`.
- Evaluation writes JSON, CSV and Markdown summaries plus per-patch predictions and Pauli images under `outputs/test/`, `outputs/airsar/` or `outputs/nisar/`. Custom runs use a separate subdirectory. Bundled weights remain unchanged.

## Code and tests

Training and evaluation are in [training.py](cwg_diff/training.py) and [evaluation.py](cwg_diff/evaluation.py). See [scale_shape.py](cwg_diff/scale_shape.py) for encoding, [cond_sampler.py](cwg_diff/inference/cond_sampler.py) for reverse diffusion and [riemann_prox.py](cwg_diff/inference/riemann_prox.py) for observation correction.

```bash
python -m pip install pytest
python -m pytest -q
```

The tests use the bundled image and synthetic inputs and require no external data. See [third-party notices](THIRD_PARTY_NOTICES.md).
