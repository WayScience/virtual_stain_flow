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
# The streaming ingestion above creates map-style `Dataset` splits containing paired grayscale JPEG images and metadata.
# 
# The JPEG is **8-bit and lossy** (evident from the montage preview). 
# Scale both channels by 255 (not 65535), preserving their relative intensities without per-image min/max scaling. 
# Native center cropping applies the same spatial region before normalization. 
# 
# The final complete well is held out before cropping, so crops from that well cannot enter training. 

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
