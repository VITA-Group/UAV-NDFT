"""
Shared pytest fixtures and configuration for testing infrastructure.
"""

import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image():
    """Create a sample image array for testing."""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.TRAIN = Mock()
    config.TEST = Mock()
    config.TRAIN.BATCH_SIZE = 1
    config.TRAIN.USE_FLIPPED = True
    config.TRAIN.BBOX_NORMALIZE_TARGETS_PRECOMPUTED = True
    config.TEST.BBOX_NORMALIZE_TARGETS_PRECOMPUTED = True
    config.PIXEL_MEANS = np.array([[[102.9801, 115.9465, 122.7717]]])
    return config


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    dataset = Mock()
    dataset.name = "test_dataset"
    dataset.num_classes = 10
    dataset.classes = [f"class_{i}" for i in range(10)]
    return dataset


@pytest.fixture
def sample_bbox():
    """Sample bounding box coordinates for testing."""
    return np.array([[10, 10, 50, 50], [20, 20, 60, 60]], dtype=np.float32)


@pytest.fixture
def sample_labels():
    """Sample class labels for testing."""
    return np.array([1, 2], dtype=np.int32)


@pytest.fixture
def mock_torch_model():
    """Mock PyTorch model for testing."""
    mock_model = Mock()
    mock_model.eval.return_value = mock_model
    mock_model.train.return_value = mock_model
    mock_model.parameters.return_value = []
    return mock_model


@pytest.fixture
def mock_dataloader():
    """Mock DataLoader for testing."""
    dataloader = Mock()
    dataloader.__iter__ = Mock(return_value=iter([]))
    dataloader.__len__ = Mock(return_value=0)
    return dataloader


@pytest.fixture
def sample_roi_data():
    """Sample ROI data for testing."""
    return {
        'boxes': np.array([[10, 10, 50, 50], [20, 20, 60, 60]], dtype=np.float32),
        'gt_classes': np.array([1, 2], dtype=np.int32),
        'gt_overlaps': np.zeros((2, 10), dtype=np.float32),
        'flipped': False,
        'seg_areas': np.array([1600, 1600], dtype=np.float32)
    }


@pytest.fixture
def mock_cuda_available():
    """Mock CUDA availability for testing."""
    with patch('torch.cuda.is_available', return_value=False):
        yield


@pytest.fixture
def sample_config_file(temp_dir):
    """Create a sample YAML configuration file."""
    config_content = """
TRAIN:
  BATCH_SIZE: 1
  USE_FLIPPED: true
  BBOX_NORMALIZE_TARGETS_PRECOMPUTED: true
  
TEST:
  BBOX_NORMALIZE_TARGETS_PRECOMPUTED: true
  
PIXEL_MEANS: [102.9801, 115.9465, 122.7717]
"""
    config_file = temp_dir / "test_config.yml"
    config_file.write_text(config_content)
    return config_file


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    with patch('logging.getLogger') as mock_get_logger:
        logger = Mock()
        mock_get_logger.return_value = logger
        yield logger


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables after each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_cv2():
    """Mock OpenCV for testing."""
    with patch('cv2.imread') as mock_imread:
        mock_imread.return_value = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        yield mock_imread


@pytest.fixture
def sample_anchors():
    """Sample anchor boxes for testing."""
    return np.array([
        [0, 0, 10, 10],
        [5, 5, 15, 15], 
        [10, 10, 20, 20]
    ], dtype=np.float32)


@pytest.fixture
def mock_network_weights():
    """Mock network weights for testing."""
    return {
        'conv1.weight': np.random.randn(64, 3, 7, 7).astype(np.float32),
        'conv1.bias': np.random.randn(64).astype(np.float32),
        'fc.weight': np.random.randn(1000, 512).astype(np.float32),
        'fc.bias': np.random.randn(1000).astype(np.float32)
    }