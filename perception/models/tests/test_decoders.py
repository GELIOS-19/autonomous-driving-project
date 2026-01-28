import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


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

# Import the classes from your module
# Assuming the code is in a file called decoders.py
from perception.models.decoders import (
    ConvolutionalDecoder,
    ConvolutionalDecoderConfig,
    DepthDecoder,
    DepthDecoderConfig,
    SemanticSegmentationDecoder,
    SemanticSegmentationDecoderConfig,
)


class TestConvolutionalDecoderConfig:
    """Test cases for ConvolutionalDecoderConfig"""

    def test_default_config(self):
        """Test that default config values are set correctly"""
        config = ConvolutionalDecoderConfig()
        assert config.latent_dim == 512
        assert config.deconv_channel_num_1 == 256
        assert config.deconv_channel_num_2 == 128
        assert config.deconv_channel_num_3 == 64
        assert config.deconv_scale_factor_1 == 2
        assert config.deconv_scale_factor_2 == 2
        assert config.output_channels == 1
        assert config.final_activation == 'none'
        assert config.softmax_dim == 1

    def test_custom_config(self):
        """Test custom configuration values"""
        config = ConvolutionalDecoderConfig(
            latent_dim=256,
            deconv_channel_num_1=128,
            output_channels=3,
            final_activation='sigmoid',
        )
        assert config.latent_dim == 256
        assert config.deconv_channel_num_1 == 128
        assert config.output_channels == 3
        assert config.final_activation == 'sigmoid'


class TestConvolutionalDecoder:
    """Test cases for ConvolutionalDecoder"""

    @pytest.fixture
    def default_decoder(self):
        return ConvolutionalDecoder()

    @pytest.fixture
    def sample_input(self):
        return torch.randn(2, 512, 16, 16)  # batch=2, channels=512, height=16, width=16

    def test_initialization(self, default_decoder):
        """Test that decoder initializes correctly"""
        assert isinstance(default_decoder, nn.Module)
        assert hasattr(default_decoder, 'config')
        assert isinstance(default_decoder.config, ConvolutionalDecoderConfig)
        assert isinstance(default_decoder.input_channel_projection, nn.Identity)

    def test_forward_pass_shape(self, default_decoder, sample_input):
        """Test forward pass returns correct shape"""
        output = default_decoder(sample_input)
        batch_size, input_channels, height, width = sample_input.shape

        # Calculate expected output dimensions after upscaling
        expected_height = (
            height
            * default_decoder.config.deconv_scale_factor_1
            * default_decoder.config.deconv_scale_factor_2
        )
        expected_width = (
            width
            * default_decoder.config.deconv_scale_factor_1
            * default_decoder.config.deconv_scale_factor_2
        )

        assert output.shape == (
            batch_size,
            default_decoder.config.output_channels,
            expected_height,
            expected_width,
        )

    def test_dynamic_projection(self):
        """Test that projection is built when input channels don't match latent_dim"""
        config = ConvolutionalDecoderConfig(latent_dim=256)
        decoder = ConvolutionalDecoder(config)

        # Initially should be identity
        assert isinstance(decoder.input_channel_projection, nn.Identity)

        # Input with different channels should trigger projection creation
        input_tensor = torch.randn(2, 512, 16, 16)  # 512 != 256
        output = decoder(input_tensor)

        # Now projection should be a Conv2d layer
        assert isinstance(decoder.input_channel_projection, nn.Conv2d)
        assert decoder.input_channel_projection.in_channels == 512
        assert decoder.input_channel_projection.out_channels == 256

    @pytest.mark.parametrize('activation', ['none', 'sigmoid', 'softmax', 'tanh'])
    def test_final_activations(self, activation):
        """Test all final activation functions"""
        config = ConvolutionalDecoderConfig(final_activation=activation)
        decoder = ConvolutionalDecoder(config)
        input_tensor = torch.randn(2, 512, 16, 16)

        output = decoder(input_tensor)
        assert output.shape[1] == config.output_channels

        # Test activation ranges
        if activation == 'sigmoid':
            assert torch.all(output >= 0) and torch.all(output <= 1)
        elif activation == 'tanh':
            assert torch.all(output >= -1) and torch.all(output <= 1)

    def test_gradient_flow(self, default_decoder, sample_input):
        """Test that gradients flow through the decoder"""
        sample_input.requires_grad = True
        output = default_decoder(sample_input)

        # Create a dummy loss and backpropagate
        loss = output.sum()
        loss.backward()

        # Check that gradients were computed
        assert sample_input.grad is not None
        assert not torch.all(sample_input.grad == 0)

    def test_different_batch_sizes(self, default_decoder):
        """Test decoder works with different batch sizes"""
        batch_sizes = [1, 4, 8]

        for batch_size in batch_sizes:
            input_tensor = torch.randn(batch_size, 512, 16, 16)
            output = default_decoder(input_tensor)
            assert output.shape[0] == batch_size


class TestDepthDecoder:
    """Test cases for DepthDecoder"""

    @pytest.fixture
    def default_depth_decoder(self):
        return DepthDecoder()

    @pytest.fixture
    def sample_input(self):
        return torch.randn(2, 512, 16, 16)

    def test_initialization(self, default_depth_decoder):
        """Test DepthDecoder initialization"""
        assert isinstance(default_depth_decoder, nn.Module)
        assert hasattr(default_depth_decoder, 'decoder_core')
        assert isinstance(default_depth_decoder.decoder_core, ConvolutionalDecoder)

    def test_forward_pass(self, default_depth_decoder, sample_input):
        """Test DepthDecoder forward pass"""
        output = default_depth_decoder(sample_input)

        # Depth decoder should output single channel with sigmoid activation
        assert output.shape[1] == 1
        # Sigmoid should be applied by default
        assert torch.all(output >= 0) and torch.all(output <= 1)

    def test_without_sigmoid(self):
        """Test DepthDecoder without sigmoid activation"""
        config = DepthDecoderConfig(apply_sigmoid=False)
        decoder = DepthDecoder(config)
        input_tensor = torch.randn(2, 512, 16, 16)

        output = decoder(input_tensor)
        # Without sigmoid, values can be outside [0, 1]
        assert output.shape[1] == 1

    def test_custom_config(self):
        """Test DepthDecoder with custom configuration"""
        config = DepthDecoderConfig(
            latent_dim=256, deconv_channel_num_1=128, apply_sigmoid=False
        )
        decoder = DepthDecoder(config)

        input_tensor = torch.randn(2, 256, 16, 16)
        output = decoder(input_tensor)
        assert output.shape[1] == 1


class TestSemanticSegmentationDecoder:
    """Test cases for SemanticSegmentationDecoder"""

    @pytest.fixture
    def default_seg_decoder(self):
        return SemanticSegmentationDecoder()

    @pytest.fixture
    def sample_input(self):
        return torch.randn(2, 512, 16, 16)

    def test_initialization(self, default_seg_decoder):
        """Test SemanticSegmentationDecoder initialization"""
        assert isinstance(default_seg_decoder, nn.Module)
        assert hasattr(default_seg_decoder, 'decoder_core')
        assert isinstance(default_seg_decoder.decoder_core, ConvolutionalDecoder)

    def test_forward_pass(self, default_seg_decoder, sample_input):
        """Test SemanticSegmentationDecoder forward pass"""
        output = default_seg_decoder(sample_input)

        # Should output num_classes channels (default 20)
        assert output.shape[1] == 20
        # By default, no softmax is applied
        assert torch.any(output < 0) or torch.any(
            output > 1
        )  # Values not constrained to [0,1]

    def test_with_softmax(self):
        """Test SemanticSegmentationDecoder with softmax activation"""
        config = SemanticSegmentationDecoderConfig(num_classes=10, apply_softmax=True)
        decoder = SemanticSegmentationDecoder(config)
        input_tensor = torch.randn(2, 512, 16, 16)

        output = decoder(input_tensor)
        assert output.shape[1] == 10

        # With softmax, channels should sum to 1 along softmax_dim
        channel_sum = output.sum(dim=config.softmax_dim)
        assert torch.allclose(channel_sum, torch.ones_like(channel_sum), atol=1e-6)

    def test_custom_num_classes(self):
        """Test with different number of classes"""
        config = SemanticSegmentationDecoderConfig(num_classes=5)
        decoder = SemanticSegmentationDecoder(config)
        input_tensor = torch.randn(2, 512, 16, 16)

        output = decoder(input_tensor)
        assert output.shape[1] == 5


class TestIntegration:
    """Integration tests for the decoder modules"""

    def test_all_decoders_same_input_shape(self):
        """Test that all decoders work with the same input shape"""
        input_tensor = torch.randn(4, 512, 32, 32)

        # Test all decoder types
        conv_decoder = ConvolutionalDecoder()
        depth_decoder = DepthDecoder()
        seg_decoder = SemanticSegmentationDecoder()

        conv_output = conv_decoder(input_tensor)
        depth_output = depth_decoder(input_tensor)
        seg_output = seg_decoder(input_tensor)

        # All should produce outputs with the same spatial dimensions
        assert conv_output.shape[2:] == depth_output.shape[2:] == seg_output.shape[2:]

        # But different channel dimensions
        assert conv_output.shape[1] == 1  # Default output_channels
        assert depth_output.shape[1] == 1  # Depth is always 1 channel
        assert seg_output.shape[1] == 20  # Default num_classes

    def test_training_mode(self):
        """Test that decoders work in training mode"""
        input_tensor = torch.randn(2, 512, 16, 16)

        decoder = ConvolutionalDecoder()
        decoder.train()  # Set to training mode

        output = decoder(input_tensor)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


def test_device_compatibility():
    """Test that decoders work on different devices"""
    input_tensor = torch.randn(2, 512, 16, 16)
    decoder = ConvolutionalDecoder()

    # Test on CPU (default)
    output_cpu = decoder(input_tensor)

    # Test on GPU if available
    if torch.cuda.is_available():
        decoder_gpu = ConvolutionalDecoder().cuda()
        input_gpu = input_tensor.cuda()
        output_gpu = decoder_gpu(input_gpu)
        assert output_gpu.device.type == 'cuda'


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))
