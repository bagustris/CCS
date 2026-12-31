import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "inference")]

import test_all_seeds_or_folds as seeds  # noqa: E402
from models.spiraconv import SpiraConvV2, SpiraConvV4  # noqa: E402
from utils.dataset import Dataset, test_dataloader as make_test_loader  # noqa: E402
from utils.generic_utils import load_config, str2bool  # noqa: E402

FRAMES = 101


class FakeAudio:
    """Random features instead of audio files."""
    sample_rate = 16000

    def load_wav(self, path):
        return torch.rand(1, 32000)

    def get_feature_from_audio(self, wav):
        return torch.rand(1, 64, FRAMES)


@pytest.fixture
def config(tmp_path):
    c = load_config(os.path.join(
        ROOT, "configs", "experiments_final_holdout", "c.json"))
    csv = tmp_path / "data.csv"
    csv.write_text("filename,label\n" + "".join(
        "%d.wav,%s\n" % (i, "positive" if i % 2 else "negative")
        for i in range(5)))
    c.dataset.update(train_csv=str(csv), eval_csv=str(csv), test_csv=str(csv),
                     max_seq_len=FRAMES)
    c.model["fc1_dim"] = 8
    c.test_config.update(batch_size=2, num_workers=0)
    return c


@pytest.mark.parametrize("model", [SpiraConvV2, SpiraConvV4])
def test_spiraconv_takes_padded_features(config, model):
    feature, _ = Dataset(config, FakeAudio())[0]
    assert model(config).eval()(feature.unsqueeze(0)).shape == (1, 1)


def test_noisy_copies_match_the_clean_clip(config):
    dataset = Dataset(config, FakeAudio(), train=False, test=True)
    dataset.test_insert_noise = True
    dataset.num_test_additive_noise = dataset.num_test_specaug = 2
    dataset.augment_wav = type("Noise", (), {
        "additive_noise": staticmethod(lambda ap, wav: wav)})
    dataset.spec_augmenter = lambda x, test: x
    feature, target, _ = dataset[0]
    assert len(feature) == len(target) == 5


def test_names_of_all_batches_are_returned(config):
    loader = make_test_loader(config, FakeAudio(), max_seq_len=FRAMES)
    preds, targets, names = seeds.test(
        None, SpiraConvV4(config), config, loader, cuda=False,
        return_target=True)
    assert names == ["%d.wav" % i for i in range(5)]
    assert len(preds) == len(targets) == 5


def test_str2bool():
    assert str2bool("True") is True
    assert str2bool("False") is False
