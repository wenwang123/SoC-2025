import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input/output paths for batch prediction.
IMAGE_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "TEST_dewarp"))
SAVE_DIR = os.path.join(BASE_DIR, "img_out")
IMAGE_EXTENSIONS = (".bmp", ".dib", ".png", ".jpg", ".jpeg", ".pbm", ".pgm", ".ppm", ".tif", ".tiff")

# The Lite network fixes the input size and output stride. The checkpoint
# supplies the foreground probability threshold.
DEVICE = "cpu"
MODEL_PATH = os.path.join(BASE_DIR, "best_p95_hd95.pth")

# Output settings.
# OUTPUT_TYPE:
#   "mask": save document segmentation result
#   "edge": save document contour edge
OUTPUT_TYPE = "mask"
EDGE_WIDTH = 2

# MIX_TYPE is used only when OUTPUT_TYPE == "mask":
#   0: blend mask with original image
#   1: save 0-255 black/white mask
MIX_TYPE = 0
BLEND_ALPHA = 0.7
