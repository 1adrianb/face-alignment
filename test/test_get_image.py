import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np


def _load_get_image():
    """Import get_image directly, stubbing missing heavy deps when absent."""
    try:
        from face_alignment import utils as utils_mod

        return utils_mod.get_image, utils_mod
    except ImportError:
        pass

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    utils_path = os.path.join(repo_root, 'face_alignment', 'utils.py')

    class _DummyTensor:
        pass

    torch_mod = types.ModuleType('torch')
    torch_mod.Tensor = _DummyTensor
    torch_hub = types.ModuleType('torch.hub')
    torch_hub.download_url_to_file = lambda *args, **kwargs: None
    torch_hub.HASH_REGEX = None
    torch_hub.get_dir = lambda: ''
    torch_mod.hub = torch_hub

    cv2_mod = types.ModuleType('cv2')

    skimage_mod = types.ModuleType('skimage')
    skimage_io = types.ModuleType('skimage.io')
    skimage_io.imread = lambda path: np.zeros((4, 4, 4), dtype=np.uint8)
    skimage_color = types.ModuleType('skimage.color')
    skimage_color.gray2rgb = lambda img: np.repeat(img[..., None], 3, axis=2)
    skimage_mod.io = skimage_io
    skimage_mod.color = skimage_color

    numba_mod = types.ModuleType('numba')
    numba_mod.jit = lambda *args, **kwargs: (lambda fn: fn)

    stubs = {
        'torch': torch_mod,
        'torch.hub': torch_hub,
        'cv2': cv2_mod,
        'skimage': skimage_mod,
        'skimage.io': skimage_io,
        'skimage.color': skimage_color,
        'numba': numba_mod,
    }

    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location('_fa_utils_test', utils_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.get_image, module


get_image, _utils_mod = _load_get_image()


class TestGetImage(unittest.TestCase):
    def test_rgba_ndarray_converted_to_rgb(self):
        rgba = np.zeros((16, 12, 4), dtype=np.uint8)
        rgba[..., :3] = 42
        rgba[..., 3] = 255

        rgb = get_image(rgba)

        self.assertEqual(rgb.shape, (16, 12, 3))
        self.assertTrue(np.array_equal(rgb, rgba[..., :3]))

    def test_rgba_file_converted_to_rgb(self):
        rgba = np.ones((10, 8, 4), dtype=np.uint8) * 128

        with patch.object(_utils_mod.io, 'imread', return_value=rgba):
            rgb = get_image('dummy.png')

        self.assertEqual(rgb.shape, (10, 8, 3))
        self.assertTrue(np.array_equal(rgb, rgba[..., :3]))

    def test_rgb_ndarray_unchanged(self):
        rgb_in = np.ones((10, 8, 3), dtype=np.uint8) * 77

        rgb_out = get_image(rgb_in)

        self.assertEqual(rgb_out.shape, (10, 8, 3))
        self.assertTrue(np.array_equal(rgb_out, rgb_in))

    def test_grayscale_ndarray_converted_to_rgb(self):
        gray = np.ones((10, 8), dtype=np.uint8) * 90

        rgb_out = get_image(gray)

        self.assertEqual(rgb_out.shape, (10, 8, 3))


if __name__ == '__main__':
    unittest.main()
