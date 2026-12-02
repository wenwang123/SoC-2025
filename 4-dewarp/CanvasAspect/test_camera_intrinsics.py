import unittest
import numpy as np

from camera_intrinsics import parse_intrinsics, normalized_for_crop, backproject_depth


class CameraIntrinsicsTest(unittest.TestCase):
    def test_full_image_pixel_centres(self):
        k = normalized_for_crop({'fx': 100, 'fy': 120, 'cx': 1, 'cy': 1},
                                (0, 0, 3, 3), (3, 3))
        p = backproject_depth(np.ones((3, 3), np.float32), k)
        np.testing.assert_allclose(p[1, 1], [0, 0, 1], atol=1e-7)
        np.testing.assert_allclose(p[1, 2], [.01, 0, 1], atol=1e-7)
        np.testing.assert_allclose(p[2, 1], [0, 1/120, 1], atol=1e-7)

    def test_crop_and_resize_same_rays(self):
        source = {'fx': 1000, 'fy': 800, 'cx': 500, 'cy': 400}
        k = normalized_for_crop(source, (100, 50, 500, 350), (200, 150))
        # Resized pixel centre (0,0) samples original coordinate (100.5,50.5).
        p = backproject_depth(np.ones((150, 200), np.float32), k)
        np.testing.assert_allclose(p[0, 0, :2],
                                   [(100.5-500)/1000, (50.5-400)/800], atol=1e-6)

    def test_invalid(self):
        with self.assertRaises(ValueError): parse_intrinsics({'fx': -1, 'fy': 1, 'cx': 0, 'cy': 0})
        with self.assertRaises(ValueError): parse_intrinsics(np.eye(2))
        with self.assertRaises(ValueError): normalized_for_crop(np.eye(3), (2, 0, 1, 2), (5, 5))


if __name__ == '__main__': unittest.main()
