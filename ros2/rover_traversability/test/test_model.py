"""The checkpoint loads strictly and one window gives maps of the right shape; CPU, random weights."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')

from rover_traversability.model import Model, add_repo_to_path  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'wayfaster/configs/temporal_model.yaml'


def test_fp16_needs_a_gpu(tmp_path):
    with pytest.raises(ValueError):
        Model(str(tmp_path / 'none.ckpt'), str(CONFIG), 'cpu', 'fp16')
    with pytest.raises(ValueError):
        Model(str(tmp_path / 'none.ckpt'), str(CONFIG), 'cpu', 'half')


@pytest.mark.parametrize('vibration', [True, False])
def test_checkpoint_loads_and_predicts(tmp_path, vibration):
    add_repo_to_path(str(REPO))
    import yaml
    from wayfaster.models.traversability_net import TravNet
    import inspect
    if vibration and 'vibration_cost' not in inspect.signature(TravNet.__init__).parameters:
        pytest.skip('this wayfaster/ has no vibration head')
    cfg = yaml.safe_load(CONFIG.read_text())['MODEL']
    from wayfaster.models import encoder_decoder
    import torchvision
    encoder_decoder.resnet34 = lambda **_: torchvision.models.resnet34(weights=None)
    net = TravNet(cfg['GRID_BOUNDS'], cfg['INPUT_SIZE'], downsample=cfg['DOWNSAMPLE'], image_dim=cfg['LATENT_DIM'],
                  temporal_length=cfg['TIME_LENGTH'], predict_depth=cfg['PREDICT_DEPTH'],
                  fuse_pcloud=cfg['FUSE_PCLOUD'], **({'vibration_cost': True} if vibration else {}))
    # Lightning layout: 'model.' prefix plus the trainer's own 'gamma'
    state = {'model.' + k: v for k, v in net.state_dict().items()}
    state['gamma'] = torch.ones(3)
    torch.save({'state_dict': state}, tmp_path / 'model.ckpt')

    model = Model(str(tmp_path / 'model.ckpt'), str(CONFIG), 'cpu')
    assert model.vibration == vibration
    T, (W, H) = model.frames, model.input_size
    nz = round((cfg['GRID_BOUNDS']['zbound'][1] - cfg['GRID_BOUNDS']['zbound'][0]) / cfg['GRID_BOUNDS']['zbound'][2])
    K = np.array([[130.0, 0, 160], [0, 130.0, 90], [0, 0, 1]])
    extr = np.tile(np.array([[0, 0, 1, 0.3], [-1, 0, 0, 0], [0, -1, 0, 0.6], [0, 0, 0, 1]], float), (T, 1, 1))
    maps = model.predict(np.full((T, 3, H, W), 0.5, np.float32), torch.zeros((T, nz, 100, 100)),
                         np.tile(K, (T, 1, 1)), extr, 0.5, 0.0)
    assert len(maps) == (1 if vibration else 2)
    for _, cost in maps:
        assert cost.shape == (100, 100) and np.isfinite(cost).all() and (0 <= cost).all() and (cost <= 1).all()
