"""Pytest configuration and shared fixtures for integration tests."""

from pathlib import Path
import pytest


# Test data directories
TEST_IMAGES_DIR = Path("test_images")
TEST_VIDEOS_DIR = Path("test_videos")
VALIDATION_DIR = TEST_IMAGES_DIR / "validation"


@pytest.fixture
def real_product_image():
    """Yield paths to real product images for integration testing."""
    test_images = []
    
    # Metal product
    metal_img = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if metal_img.exists():
        test_images.append(("test_000_metal.jpg", metal_img, "metal"))
    
    # Plastic product
    plastic_img = TEST_IMAGES_DIR / "test_001_plastic.jpg"
    if plastic_img.exists():
        test_images.append(("test_001_plastic.jpg", plastic_img, "plastic"))
    
    # Browline product
    for candidate in ["test_004_browline.jpg", "test_browline.jpg"]:
        browline_img = TEST_IMAGES_DIR / candidate
        if browline_img.exists():
            test_images.append((candidate, browline_img, "browline"))
            break
    
    # Cat-eye product
    cat_eye_img = TEST_IMAGES_DIR / "test_002_cat_eye.jpg"
    if cat_eye_img.exists():
        test_images.append(("test_002_cat_eye.jpg", cat_eye_img, "cat_eye"))
    
    return test_images


@pytest.fixture
def sample_video():
    """Yield path to sample video for integration testing."""
    # Look for test videos
    video_files = []
    
    if TEST_VIDEOS_DIR.exists():
        video_files = list(TEST_VIDEOS_DIR.glob("*.mp4"))
        video_files.extend(TEST_VIDEOS_DIR.glob("*.mov"))
    
    if video_files:
        return video_files[0]
    
    return None


@pytest.fixture
def calibrated_job():
    """Return mock calibrated job data for video processing tests."""
    return {
        "job_id": "test_job_001",
        "frames": [],
        "calibration": {
            "known_frame_width_mm": 142.5,
            "known_lens_width_mm": 52.0,
            "known_bridge_width_mm": 18.0,
            "known_temple_length_mm": 140.0,
            "confirmed": True,
            "source": "merchant"
        },
        "require_merchant_confirmation": True,
        "created_at": "2024-12-15T00:00:00Z",
        "status": "pending_approval"
    }


@pytest.fixture
def ground_truth_data():
    """Load ground truth measurement data for test products."""
    import json
    
    ground_truths = {}
    
    if VALIDATION_DIR.exists():
        for gt_file in VALIDATION_DIR.glob("*_gt.json"):
            test_name = gt_file.stem.replace("_gt", "")
            with open(gt_file) as f:
                ground_truths[test_name] = json.load(f)
    
    return ground_truths


@pytest.fixture(scope="session")
def output_base_dir(tmp_path_factory):
    """Create a session-scoped output directory for test artifacts."""
    return tmp_path_factory.mktemp("integration_outputs")
