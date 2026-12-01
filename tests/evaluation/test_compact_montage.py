import numpy as np
import pytest
from PIL import Image

from virtual_stain_flow.evaluation.visualization import plot_predictions_grid


@pytest.mark.parametrize("shape", [(128, 128), (256, 256), (128, 256)])
def test_compact_png_preserves_patch_resolution(tmp_path, shape):
    height, width = shape
    patches = np.zeros((1, 1, height, width))
    raw = np.zeros((1, 1, 512, 512))
    path = tmp_path / "montage.png"
    fig = plot_predictions_grid(
        patches, patches, patches, raw_images=raw,
        save_path=str(path), compact_save=True, show_plot=False,
    )

    with Image.open(path) as image:
        assert image.format == "PNG"
        dpi_x, dpi_y = image.info["dpi"]
    bounds = fig.axes[1].get_position()
    assert bounds.width * fig.get_figwidth() * dpi_x == pytest.approx(width, abs=1)
    assert bounds.height * fig.get_figheight() * dpi_y == pytest.approx(height, abs=1)
