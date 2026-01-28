import sys
from pathlib import Path
from typing import List, Tuple

import pytest
import torch


def find_project_root() -> Path:
    start_dir: Path = Path(__file__).resolve().parent
    current_dir: Path = start_dir
    while True:
        marker_found: bool = (current_dir / 'ROOT').exists()
        if marker_found:
            root_str: str = str(current_dir)
            if root_str not in sys.path:
                return Path(root_str)
            return current_dir
        if current_dir.parent == current_dir:
            raise RuntimeError('Could not find project root')
        current_dir = current_dir.parent


sys.path.insert(0, str(find_project_root()))

# Adjust this import to your package layout:
from perception.models.transformers import FusionTransformer, FusionTransformerConfig


def _make_dummy_feature_pyramids(
    batch_size: int,
    channels_per_scale: Tuple[int, int, int, int],
    image_hw_per_scale: List[Tuple[int, int]],
    lidar_hw_per_scale: List[Tuple[int, int]],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    image_feature_maps: List[torch.Tensor] = []
    lidar_feature_maps: List[torch.Tensor] = []
    scale_index: int = 0
    while scale_index < 4:
        image_feature_maps.append(
            torch.randn(
                batch_size,
                channels_per_scale[scale_index],
                image_hw_per_scale[scale_index][0],
                image_hw_per_scale[scale_index][1],
            )
        )
        lidar_feature_maps.append(
            torch.randn(
                batch_size,
                channels_per_scale[scale_index],
                lidar_hw_per_scale[scale_index][0],
                lidar_hw_per_scale[scale_index][1],
            )
        )
        scale_index += 1
    return image_feature_maps, lidar_feature_maps


def test_shapes_and_tokens_cpu() -> None:
    torch.manual_seed(0)

    config = FusionTransformerConfig(
        channels_per_scale=(72, 216, 576, 1512),
        image_anchor_hw=(5, 22),
        lidar_anchor_hw=(8, 8),
        num_layers_per_scale=1,
        use_velocity=True,
    )
    module = FusionTransformer(config)

    batch_size: int = 2
    image_hw = [(40, 176), (20, 88), (10, 44), (5, 22)]
    lidar_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]
    image_maps, lidar_maps = _make_dummy_feature_pyramids(
        batch_size=batch_size,
        channels_per_scale=config.channels_per_scale,
        image_hw_per_scale=image_hw,
        lidar_hw_per_scale=lidar_hw,
    )

    velocity_tensor = torch.randn(batch_size)

    fused_image_maps, fused_lidar_maps = module(image_maps, lidar_maps, velocity_tensor)

    assert isinstance(fused_image_maps, list) and isinstance(fused_lidar_maps, list)
    assert len(fused_image_maps) == 4 and len(fused_lidar_maps) == 4

    scale_index: int = 0
    while scale_index < 4:
        img_out = fused_image_maps[scale_index]
        bev_out = fused_lidar_maps[scale_index]

        assert img_out.shape[0] == batch_size
        assert bev_out.shape[0] == batch_size

        assert img_out.shape[1] == config.channels_per_scale[scale_index]
        assert bev_out.shape[1] == config.channels_per_scale[scale_index]

        assert (img_out.shape[2], img_out.shape[3]) == image_hw[scale_index]
        assert (bev_out.shape[2], bev_out.shape[3]) == lidar_hw[scale_index]

        scale_index += 1

    tokens_per_image = config.image_anchor_hw[0] * config.image_anchor_hw[1]
    tokens_per_lidar = config.lidar_anchor_hw[0] * config.lidar_anchor_hw[1]
    total_tokens = tokens_per_image + tokens_per_lidar

    scale_index = 0
    while scale_index < 4:
        pe = module.positional_embeddings[scale_index]
        assert tuple(pe.shape) == (
            1,
            total_tokens,
            config.channels_per_scale[scale_index],
        )
        scale_index += 1


def test_velocity_semantics() -> None:
    config = FusionTransformerConfig(use_velocity=True)
    module = FusionTransformer(config)

    batch_size: int = 1
    image_hw = [(40, 176), (20, 88), (10, 44), (5, 22)]
    lidar_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]
    image_maps, lidar_maps = _make_dummy_feature_pyramids(
        batch_size=batch_size,
        channels_per_scale=config.channels_per_scale,
        image_hw_per_scale=image_hw,
        lidar_hw_per_scale=lidar_hw,
    )

    with pytest.raises(ValueError):
        _ = module(image_maps, lidar_maps, velocity=None)

    velocity_vector_b = torch.randn(batch_size)
    velocity_vector_b1 = torch.randn(batch_size, 1)

    out1 = module(image_maps, lidar_maps, velocity_vector_b)
    out2 = module(image_maps, lidar_maps, velocity_vector_b1)
    assert isinstance(out1, tuple) and isinstance(out2, tuple)


def test_channel_mismatch_raises() -> None:
    config = FusionTransformerConfig()
    module = FusionTransformer(config)

    batch_size: int = 1
    image_hw = [(40, 176), (20, 88), (10, 44), (5, 22)]
    lidar_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]

    bad_channels = (999, 216, 576, 1512)
    image_maps_bad, lidar_maps_good = _make_dummy_feature_pyramids(
        batch_size=batch_size,
        channels_per_scale=bad_channels,
        image_hw_per_scale=image_hw,
        lidar_hw_per_scale=lidar_hw,
    )

    with pytest.raises(AssertionError):
        _ = module(image_maps_bad, lidar_maps_good, velocity=torch.randn(batch_size))


def test_grad_flow() -> None:
    torch.manual_seed(0)

    config = FusionTransformerConfig(
        channels_per_scale=(72, 216, 576, 1512),
        image_anchor_hw=(5, 22),
        lidar_anchor_hw=(8, 8),
        num_layers_per_scale=2,
        use_velocity=True,
    )
    module = FusionTransformer(config)

    batch_size: int = 2
    image_hw = [(40, 176), (20, 88), (10, 44), (5, 22)]
    lidar_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]
    image_maps, lidar_maps = _make_dummy_feature_pyramids(
        batch_size=batch_size,
        channels_per_scale=config.channels_per_scale,
        image_hw_per_scale=image_hw,
        lidar_hw_per_scale=lidar_hw,
    )

    for t in image_maps + lidar_maps:
        t.requires_grad_(True)

    velocity_tensor = torch.randn(batch_size)

    fused_image_maps, fused_lidar_maps = module(image_maps, lidar_maps, velocity_tensor)

    loss_value = 0.0
    for fmap in fused_image_maps + fused_lidar_maps:
        loss_value = loss_value + fmap.mean()
    loss_value.backward()

    num_params_with_grad = sum(
        int(p.grad is not None and torch.isfinite(p.grad).all())
        for p in module.parameters()
    )
    assert num_params_with_grad > 0


@pytest.mark.parametrize(
    'device_str', ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
)
def test_device_placement(device_str: str) -> None:
    config = FusionTransformerConfig()
    module = FusionTransformer(config).to(device_str)

    batch_size: int = 1
    image_hw = [(40, 176), (20, 88), (10, 44), (5, 22)]
    lidar_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]
    image_maps_cpu, lidar_maps_cpu = _make_dummy_feature_pyramids(
        batch_size=batch_size,
        channels_per_scale=config.channels_per_scale,
        image_hw_per_scale=image_hw,
        lidar_hw_per_scale=lidar_hw,
    )
    image_maps = [t.to(device_str) for t in image_maps_cpu]
    lidar_maps = [t.to(device_str) for t in lidar_maps_cpu]
    velocity_tensor = torch.randn(batch_size, device=device_str)

    fused_image_maps, fused_lidar_maps = module(image_maps, lidar_maps, velocity_tensor)

    for t in fused_image_maps + fused_lidar_maps:
        assert t.device.type == device_str


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))
