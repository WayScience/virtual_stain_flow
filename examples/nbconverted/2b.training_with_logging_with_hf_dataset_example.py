#!/usr/bin/env python
# coding: utf-8

# # Train U-Net with logging using a Hugging Face image dataset
# 
# Predict **ch05 DNA** from **ch07 middle-plane brightfield** using the `greasycat/cpjump_jpeg_q50_8b` export of plate BR00116991. Stream the first four consecutive wells from the selected shard, pair channels by acquisition key, and materialize train/validation HF splits before making native 128×128 center-crop views.
# 
# Execute the preparation and configuration cells to inspect pairs and verify inference. The training loop is a separate cell and requires the configured MLflow tracking store. This is a small demonstration using lossy 8-bit JPEGs, not the original quantitative microscopy TIFFs.
# 
# ## Pre-requisite
# A mlflow tracking server must be started separate of training!
# 
# e.g.
# ```{bash}
# mlflow server \
# # optionally configure backend location if you don't want mlflow to auto select for you
# # --backend-store-uri [some location / mlflow.sqlite] \
# # --default-artifact-root [some location / artifacts] \
#   --serve-artifacts \
#   --host 127.0.0.1 \
#   --port 5000 # change port if conflict
# ```

# ## Dependencies

# In[1]:


import tempfile
import re

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
import torch
from torch.utils.data import DataLoader
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
from mlflow.tracking import MlflowClient
from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset

from virtual_stain_flow.datasets import HuggingFaceImageDataset
from virtual_stain_flow.transforms.normalizations import MaxScaleNormalize
from virtual_stain_flow.evaluation.visualization import plot_dataset_grid
from virtual_stain_flow.trainers.logging_trainer import SingleGeneratorTrainer
from virtual_stain_flow.vsf_logging.MlflowLogger import MlflowLogger
from virtual_stain_flow.vsf_logging.callbacks.PlotCallback import PlotPredictionCallback
from virtual_stain_flow.models.unet import UNet


# ## Retrieve Data from HF
# 
# ### Data source and prediction task
# 
# This demo uses the [Hugging Face CPJUMP JPEG export](https://huggingface.co/datasets/greasycat/cpjump_jpeg_q50_8b), distributed as **WebDataset tar shards**. 
# It is derived from JUMP pilot microscopy data; see the [CPJUMP1 project](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1) for the original experiment and metadata. 
# We select only the plate shard named `BR00116991__2020-11-05T19_51_35-Measurement1.tar.gz` for demo purposes.
# 
# | Role | Acquisition channel | Meaning in this example |
# | --- | --- | --- |
# | Input | ch07 | Middle-plane brightfield image |
# | Target | ch05 | DNA fluorescence image |
# 
# Each streamed record contains an acquisition key (`__key__`) and compressed JPEG data (`jpg`). 
# The repository name identifies a quality-50, 8-bit JPEG export, the repository currently has no dataset card documenting its upstream intensity conversion.

# In[2]:


REPO = "greasycat/cpjump_jpeg_q50_8b"
SHARD = "BR00116991__2020-11-05T19_51_35-Measurement1.tar.gz"
N_WELLS = 4
INPUT_CHANNEL = 7  # ch07: middle-plane brightfield
TARGET_CHANNEL = 5  # ch05: DNA
CROP_SIZE = 128
# Let the OS choose a temporary location; keep the handle alive for this session.
cache_tmp = tempfile.TemporaryDirectory(prefix="vsf-hf-")
CACHE_DIR = cache_tmp.name

# HF streaming is only used for ingestion; the VSF adapter needs map-style splits.
# Keep compressed JPEG bytes without decoding while pairing channels.
stream = load_dataset(
    REPO, data_files={"train": SHARD}, split="train", streaming=True,
    cache_dir=CACHE_DIR,
).cast_column("jpg", HFImage(decode=False))
wells, pairs = [], {}
for row in stream:
    key = row["__key__"]
    match = re.search(r"(?:^|/)r(\d+)c(\d+)f\d+p\d+-ch(\d+)sk", key)
    if match is None:
        continue
    r, c, ch = map(int, match.groups())
    well = f"{chr(64 + r)}{c:02d}"
    # This shard is ordered by well: collect the first N consecutive wells.
    if well not in wells:
        if len(wells) == N_WELLS:
            break
        wells.append(well)
        print(f"Reading well {well}")
    if ch not in (INPUT_CHANNEL, TARGET_CHANNEL):
        continue
    # Preserve FOV/site/plane/acquisition identifiers; remove only the channel.
    pair_id = re.sub(r"-ch\d+(?=sk)", "", key)
    pair = pairs.setdefault(pair_id, {"key": pair_id, "well": well})
    column = "input" if ch == INPUT_CHANNEL else "target"
    if column in pair:
        raise ValueError(f"Duplicate {column} image for pair {pair_id}")
    pair[column] = {"bytes": row["jpg"]["bytes"], "path": None}

samples = [pair for pair in pairs.values() if "input" in pair and "target" in pair]
print(f"Complete pairs: {len(samples)} / {len(pairs)}")
complete_wells = [well for well in wells if any(s["well"] == well for s in samples)]
if len(complete_wells) < 2:
    raise ValueError("Need complete ch07/ch05 pairs from at least two wells.")
test_well = complete_wells[-1]
features = Features({
    "key": Value("string"), "well": Value("string"),
    "input": HFImage(), "target": HFImage(),
})
ds = DatasetDict({
    "train": Dataset.from_list([s for s in samples if s["well"] != test_well], features=features),
    "test": Dataset.from_list([s for s in samples if s["well"] == test_well], features=features),
})
assert set(ds["train"]["well"]).isdisjoint(ds["test"]["well"])
print("Held-out well:", test_well)
print(ds)
# Both HF ingestion cache and paired data stay under the temporary directory.
# TemporaryDirectory removes its files when the handle is cleaned up.
ds.save_to_disk(f"{CACHE_DIR}/paired")


# ## Prepare native HF datasets and centered 128×128 crops
# 
# ### From JPEG pairs to tensors
# 
# `HuggingFaceImageDataset` wraps each map-style HF split, declares `input` and `target` as image columns, and reads the selected planes without automatic intensity scaling. JPEGs must decode to nonempty numeric **grayscale H×W arrays** with matching dimensions; RGB images are not silently converted. The notebook also checks that sampled raw crops have `uint8` dtype.
# 
# `.center_crop(CROP_SIZE)` creates one native view sample for each source pair. For a source width $W$ and height $H$, the top-left corner is $x=\lfloor(W-128)/2\rfloor$, $y=\lfloor(H-128)/2\rfloor$. Both channels use the same 128×128 region; there is **no resizing, padding, or image registration**, and a source smaller than the crop raises an error. Creating the view decodes active image planes to determine dimensions but does not retain those pixel arrays. Source metadata and row mapping are preserved.
# 
# On sample access, the adapter decodes the requested images, extracts the crop, and stacks each channel into **C×H×W** arrays. `get_raw_item()` returns unnormalized arrays. Inherited `__getitem__()` then applies `MaxScaleNormalize(255)` and returns float32 PyTorch tensors. For these nonnegative 8-bit images, normalization is simply $v_{\mathrm{tensor}}=v_{\mathrm{JPEG}}/255$, giving values in [0, 1]. It does **not** normalize each image by its own maximum or recover the original fluorescence intensity scale. A loader batch has shape **B×1×128×128** for both BF and DNA.
# 
# No gamma correction, augmentation, segmentation, background subtraction, or constant-target filtering is applied. Sparse or nearly flat DNA center crops remain in training. The first up-to-five samples of each split are previewed; these are deterministic examples, not a representative random sample. Plot display scaling can enhance faint contrast without changing the tensors used for training.
# 
# ### Optional tiling
# 
# Replace `.center_crop(CROP_SIZE)` with `.tile(CROP_SIZE)` to obtain all full non-overlapping 128×128 tiles on a centered grid. Edge remainders are omitted, and each tile repeats its source metadata. Perform this after the well split, as here, so every tile from a held-out source remains held out. Tiling increases the number of regions but does not create additional independent wells.

# In[3]:


crop_datasets = {
    split: HuggingFaceImageDataset(
        ds[split], image_columns=["input", "target"],
        input_channel_keys="input", target_channel_keys="target",
        transforms=[MaxScaleNormalize(255)],
    ).center_crop(CROP_SIZE)
    for split in ("train", "test")
}
preview_indices = {
    split: list(range(min(5, len(dataset))))
    for split, dataset in crop_datasets.items()
}
for split, dataset in crop_datasets.items():
    raw_input, raw_target = dataset.get_raw_item(0)
    assert raw_input.dtype == raw_target.dtype == np.uint8, "Expected grayscale 8-bit JPEG planes."
    sample_input, sample_target = dataset[0]
    assert sample_input.shape == sample_target.shape == (1, CROP_SIZE, CROP_SIZE)
    assert torch.isfinite(sample_input).all() and torch.isfinite(sample_target).all()
    assert 0 <= sample_input.min() <= sample_input.max() <= 1
    assert 0 <= sample_target.min() <= sample_target.max() <= 1
    print(split, "pairs:", len(dataset), "wells:", sorted(set(dataset.metadata["well"])))
    print("BF/DNA ranges:", (sample_input.min().item(), sample_input.max().item()),
          (sample_target.min().item(), sample_target.max().item()))
    fig = plot_dataset_grid(dataset, indices=preview_indices[split], show_plot=False)
    display(fig)
    plt.close(fig)


# ## Configure and train
# 
# The U-Net maps one BF channel to one DNA channel and uses a sigmoid output for normalized predictions. Training uses Adam with learning rate `2e-4`, batch size 32, and 150 epochs. With 27 center-crop training samples, the default loader currently produces only one training batch per epoch; this is a workflow demo, not a tuned benchmark.
# 
# The objective is **L1 − MS-SSIM**: minimize absolute pixel error while maximizing structural similarity. MS-SSIM uses a fixed normalized data range of 1.0 and four scales suitable for 128×128 crops. The negative weight belongs to the similarity term; the combined objective may be negative and is not a standalone image-quality score. Very sparse DNA targets can make structural comparisons less informative, so inspect both separate metrics and prediction plots.
# 
# The configuration cell builds loaders, callbacks, optimizer, and trainer, then checks a two-sample prediction under `torch.no_grad()` in evaluation mode. It performs no optimizer step. Only the separate **Start training** cell begins optimization and contacts MLflow. The training loader shuffles samples; validation does not. A Torch seed is set, but this alone does not guarantee fully deterministic CUDA runs.
# 
# MLflow records losses, configuration, model checkpoints, and prediction plots from fixed preview indices. The run tags record the HF repository, shard, channels, held-out well, and crop size. Best-model selection uses A04 validation, so any final generalization claim requires additional held-out wells or plates that were not used for tuning.

# In[4]:


# Configure training without contacting MLflow or starting the training loop.
SEED = 42
torch.manual_seed(SEED)
epochs = 150
batch_size = 32
learning_rate = 2e-4
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TRACKING_URI = "http://127.0.0.1:5000" # should match the MLflow server URI
EXPERIMENT_NAME = "vsf_examples"
RUN_NAME = "Example UNet CPJUMP1 BR00116991 ch07 BF to ch05 DNA"

train_loader = DataLoader(crop_datasets["train"], batch_size=batch_size, shuffle=True)
test_loader = DataLoader(crop_datasets["test"], batch_size=batch_size, shuffle=False)
fully_conv_unet = UNet(
    in_channels=1, out_channels=1, depth=4,
    encoder_down_block="conv", decoder_up_block="convt", act_type="sigmoid",
)
optimizer = torch.optim.Adam(fully_conv_unet.parameters(), lr=learning_rate)

plot_callback = PlotPredictionCallback(
    name="plot_callback_with_train_data", dataset=crop_datasets["train"],
    indices=preview_indices["train"], plot_metrics=[torch.nn.L1Loss()],
    every_n_epochs=1, show_plot=False, wspace=0.025, hspace=0.05,
    tag="plot_train_predictions",
)
plot_callback_val = PlotPredictionCallback(
    name="plot_callback_with_val_data", dataset=crop_datasets["test"],
    indices=preview_indices["test"], plot_metrics=[torch.nn.L1Loss()],
    every_n_epochs=1, show_plot=False, wspace=0.025, hspace=0.05,
    tag="plot_heldout_predictions",
)
trainer = SingleGeneratorTrainer(
    model=fully_conv_unet, optimizer=optimizer,
    losses=[
        torch.nn.L1Loss(),
        MultiScaleStructuralSimilarityIndexMeasure(
            data_range=1.0, kernel_size=11, sigma=1.5,
            # Four scales fit 128x128 crops (five scales require >160 pixels).
            betas=(0.0448, 0.2856, 0.3001, 0.2363),
        ),
    ],
    loss_weights=[1.0, -1.0], device=device,
    train_loader=train_loader, val_loader=test_loader, test_loader=None,
)
# Inference smoke test only: no optimizer step or parameter updates.
was_training = fully_conv_unet.training
fully_conv_unet.eval()
with torch.no_grad():
    batch_input, batch_target = next(iter(test_loader))
    prediction = fully_conv_unet(batch_input[:2].to(device))
    assert prediction.shape == batch_target[:2].shape
    assert torch.isfinite(prediction).all()
fully_conv_unet.train(was_training)
print("Ready to train on", device, "| batch:", tuple(batch_input.shape),
      "| prediction:", tuple(prediction.shape))


# ### Start training
# 
# Run the following cell when ready. It requires an MLflow server at `TRACKING_URI` (or change that setting to your tracking store). The preceding cell only builds the trainer and checks inference; it does not train or create an MLflow run. The 150-epoch loop below is intentionally separate.

# In[5]:


logger = MlflowLogger(
    name="logger", experiment_name=EXPERIMENT_NAME, tracking_uri=TRACKING_URI,
    run_name=RUN_NAME,
    description="8-bit JPEG demo: ch07 middle brightfield to ch05 DNA; held-out well validation",
    target_channel_name="DNA (ch05)",
    tags={"hf_repo": REPO, "hf_shard": SHARD, "input_channel": "ch07",
          "target_channel": "ch05", "heldout_well": test_well,
          "crop_size": str(CROP_SIZE)},
    callbacks=[plot_callback, plot_callback_val],
    save_model_at_train_end=True, save_model_every_n_epochs=1, save_best_model=True,
)
trainer.train(logger=logger, epochs=epochs)


# In[6]:


logger.end_run()


# ## Visualize training outcome through MLflow client

# ### Display the last logged prediction plot artifact

# In[7]:


client = MlflowClient(tracking_uri=TRACKING_URI)
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
run = None
if experiment is None:
    print(f"Experiment {EXPERIMENT_NAME!r} not found; run training first.")
else:
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    if not runs:
        print(f"No runs found with name {RUN_NAME!r}")
    else:
        run = runs[0]
        print("Run ID:", run.info.run_id)
        artifacts = client.list_artifacts(run.info.run_id, path="plots/epoch/plot_train_predictions/")
        png_files = [artifact for artifact in artifacts if artifact.path.endswith(".png")]
        if not png_files:
            print("No prediction plots logged yet.")
        else:
            most_recent_png = max(png_files, key=lambda a: int(a.path.split("_")[-1].split(".")[0]))
            local_path = client.download_artifacts(run.info.run_id, most_recent_png.path)
            with PILImage.open(local_path) as img:
                plt.figure(figsize=(12, 10))
                plt.imshow(img)
                plt.axis("off")
                plt.title(f"Predictions - {most_recent_png.path.split('/')[-1]}")
                plt.tight_layout()
                plt.show()


# This example uses only 27 training pairs and nine held-out pairs. Some center crops contain little or no DNA signal; they remain eligible rather than being silently filtered. The previews reveal these sparse crops before training.
# 
# For a more informative experiment:
# - Use more wells and a separate final test set; A04 is used for validation/model selection here.
# - Consider native `.tile(CROP_SIZE)` to obtain more regions without changing the well assignments.
# - Tune learning rate, training duration, and loss weights.
# - Use the original microscopy data rather than lossy JPEGs for quantitative fluorescence prediction.

# ### Also visualize metrics from tracking

# In[8]:


if run is None:
    print("Run training and load a run above before inspecting metrics.")
else:
    for metric_name in run.data.metrics:
        history = client.get_metric_history(run.info.run_id, metric_name)
        if not history:
            continue
        plt.figure()
        plt.plot([m.step for m in history], [m.value for m in history], marker="o")
        plt.title(f"{metric_name} (run {run.info.run_id})")
        plt.xlabel("step")
        plt.ylabel(metric_name)
        plt.grid(True)
        plt.tight_layout()


# After training, compare training and held-out L1/MS-SSIM trajectories and the prediction plots. Improvement on this tiny dataset alone is not evidence of generalization.
