# GPU handoff for the other assistant

The zip in `archives/DermaReport_gpu_handoff.zip` is the December snapshot. That snapshot still has `predict_gpu.py` next to `config.py` in the project root. The live code in this repository now lives in the `dermareport` package. The log of that run is `docs/RUN_LOG.md`.

You are the assistant on a computer that has an NVIDIA GPU. The project owner is on a laptop with no usable GPU. Do the inference here. Do not train anything, and do not leave the heavy scoring for the laptop.

Read this file completely before you run a command. Also read `docs/ANALYSIS_PLAN.md`. Those settings are locked.

## What this package is

The zip contains the code and the trained weights. It does not contain the photographs. Those are large, and this machine downloads them.

Trained weights, already finished, do not retrain them:

- `outputs/models/resnet18_seed42.pt` through `resnet18_seed46.pt`
- `outputs/models/unet_best.pt`

The ResNet ensemble is five ImageNet-initialized ResNet18 models, seeds 42, 43, 44, 45, 46, 15 epochs, image size 224. At scoring time each model runs 20 Monte Carlo dropout passes (`dropout 0.3`). The U-Net writes a lesion mask. BCN has no expert outline, so its later ABCD features use these predicted masks.

## Setup

1. Unzip so the folder layout stays intact. `predict_gpu.py` must sit next to `config.py`.
2. Confirm the GPU:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

3. Install the CUDA build of PyTorch from https://pytorch.org first. `pip install torch` often installs the CPU build, and this job must not run on CPU. Then:

```bash
pip install -r requirements.txt
```

4. From this folder, run:

```bash
python predict_gpu.py
```

If the GPU runs out of memory, stop and rerun with a smaller batch only:

```bash
python predict_gpu.py --batch-size 32
```

That is the only change you may make. Record it in `RUN_LOG.md`.

The script is safe to start again after a disconnect. Finished Monte Carlo passes sit in `outputs/predict_cache/`, and a finished output file is skipped.

## What the script does, in order

1. Downloads ISIC 2017 validation (150 images) and test (600) if they are missing.
2. Scores both with the five ResNet models, 20 dropout passes each. Fits the temperature on validation only. Writes `outputs/predictions_isic.npz`.
3. Downloads the ISIC training images. They are used only for an overlap check, not for scoring.
4. Downloads the BCN20000 subset (collection 249, seed 42, about 2000 images) into `datasets/bcn20000/`. The id list `subset.csv` is frozen the first time it is written. Never delete it and never draw a new subset.
5. Refuses to continue if any BCN image matches ISIC train, validation, or test by id or file hash.
6. Scores BCN with the same models and the same validation temperature. Does not fit a new temperature. Writes `outputs/predictions_bcn.npz`.
7. Writes U-Net masks for the ISIC test images and the BCN images to `outputs/masks_unet/test/` and `outputs/masks_unet/bcn/`.

## Do not

- Do not train, and do not pass `--allow-cpu`.
- Do not change seeds, dropout passes, image size, epoch count, or `config.py`.
- Do not fit temperature, a threshold, a cost, or a referral rate on ISIC test or on BCN.
- Do not print a BCN score and then edit the run to improve it. One pass, then stop.
- Do not copy `outputs/predict_cache/` from the laptop into this folder. Those passes are partial and were computed on CPU. This run starts clean.
- Do not upload BCN images, or the BCN mask folder, to GitHub, Hugging Face, or any public link. The photographs are CC-BY-NC. `subset.csv` and `predictions_bcn.npz` are fine to send back to the project owner.

## Event log

`predict_gpu.py` appends a block to `RUN_LOG.md` at every stage. Each block ends with an empty `- comment:` line.

After every event, and after any error, retry, or choice you make, write that comment in your own words before you go on. Say what command ran, what the machine printed, which file appeared, and whether anything was changed. "Done" is not a comment. The project owner will read this log to see what happened on this machine.

If a download fails part way, run `python predict_gpu.py` again. It skips files already on disk. Comment on the failure and the retry.

## Send these back

Zip and return only:

- `RUN_LOG.md` with every comment filled in
- `outputs/predictions_isic.npz`
- `outputs/predictions_bcn.npz`
- `datasets/bcn20000/subset.csv`
- `outputs/masks_unet/test/`
- `outputs/masks_unet/bcn/`

Do not send the photograph folders. They are large, and the laptop already has the ISIC images.
