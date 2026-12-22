# Document Scanner (OpenCV + Python)

A lightweight command-line document scanner built with OpenCV, `imutils`, and `scikit-image`. It detects the 4 corners of a document in an image, applies a top-down perspective transform, and converts the result into a clean, high-contrast black-and-white scan.

## How It Works
1. **Edge Detection:** Converts the image to grayscale, applies Gaussian blur, and extracts edges using Canny edge detection.
2. **Contour Approximation:** Finds the largest 4-point polygon contour (`cv2.approxPolyDP`) representing the page boundaries.
3. **Perspective Transform & Binarization:** Deskews the document into a bird's-eye view (`four_point_transform`) and applies adaptive Gaussian thresholding (`threshold_local`) for a crisp scan effect.


