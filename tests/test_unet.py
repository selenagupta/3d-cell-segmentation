"""Deep-learning segmentation: model shapes, tiled prediction, cells from probabilities, training and resuming."""

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

torch = pytest.importorskip("torch")

import unet_3d as U  # noqa: E402
from synthetic import membrane_tissue  # noqa: E402


def test_model_output_shape():
    model = U.UNet3D(base=4, levels=3).eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 1, 16, 32, 40))
    assert y.shape == (1, 2, 16, 32, 40)


class Pointwise(torch.nn.Module):
    """Stands in for a network: each voxel's output depends on that voxel only, so tiling must not show."""

    config = dict(levels=3)

    def forward(self, x):
        return torch.cat([3 * x - 1, 1 - 2 * x], 1)


@pytest.mark.parametrize("shape", [(20, 70, 50), (10, 20, 20)])
def test_tiles_cover_the_volume_exactly(shape):
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    prob = U.probabilities(Pointwise(), x, tile=(16, 32, 32), overlap=(4, 8, 8))
    expect = 1 / (1 + np.exp(-np.stack([3 * x - 1, 1 - 2 * x])))
    assert prob.shape == (2, *shape) and np.allclose(prob, expect, atol=1e-5)


def test_cells_from_true_faces():
    img, truth = membrane_tissue((48, 192, 192), rng=3)
    b, spacing = 2, (0.29, 0.42, 0.42)
    t = U.targets(truth[:, ::b, ::b]).astype(np.float32)
    prob = np.stack([ndi.gaussian_filter(t[0], 0.7), t[1]])  # soft faces, as a network gives
    labels, tissue = U.cells_from(prob, spacing, b, truth.shape)
    s = U.scores(truth, labels, min_voxels=30 / (0.29 * 0.21 * 0.21))  # slivers under 30 µm³ left out
    assert labels.shape == truth.shape and s["f1"] > 0.95 and s["mean_iou"] > 0.9 and s["merged"] == 0, s


def test_scores_count_merges_and_splits():
    truth = np.zeros((4, 4, 12), np.uint16)
    truth[..., :4], truth[..., 4:8], truth[..., 8:] = 1, 2, 3
    pred = truth.copy()
    pred[pred == 2] = 1  # cells 1 and 2 merged
    pred[..., 10:] = 4  # cell 3 split in two
    s = U.scores(truth, pred)
    assert s["merged"] == 1 and s["split"] == 1 and s["matched"] == 0 and s["true_cells"] == 3


def test_training_stops_and_resumes(tmp_path):
    args = ["train", "-o", str(tmp_path), "--iterations", "40", "--batch", "2", "--patch", "16", "32", "32",
            "--base", "4", "--levels", "3", "--synthetic", "2", "--val", "1", "--shape", "24", "96", "96",
            "--val-every", "20", "--save-every", "20", "--workers", "1"]
    U.main(args + ["--stop-after", "20"])  # as if the cluster job hit its time limit
    assert (tmp_path / "checkpoint.pt").exists() and not (tmp_path / "model.pt").exists()
    U.main(args)  # the same command again continues from the checkpoint
    hist = pd.read_csv(tmp_path / "history.csv")
    assert hist.iteration.tolist() == [20, 40]
    assert hist.train_loss.iloc[-1] < hist.train_loss.iloc[0]
    model = U.load(tmp_path / "model.pt")
    x = np.random.default_rng(1).random((12, 40, 40), dtype=np.float32)
    assert U.probabilities(model, x).shape == (2, 12, 40, 40)
