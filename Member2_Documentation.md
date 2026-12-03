
# Member 2 - Segmentation and Recognition Pipeline

## 1. Project Overview
This module processes handwritten Arabic-Indic numbers,
segments individual digits, and recognizes them using a trained CNN.

## 2. Image Preprocessing
The pipeline prepares input images and extracts individual digit
regions before passing them to the recognition model.

## 3. Digit Segmentation
The segmentation module detects connected digit regions and
generates individual digit crops.

Selected configuration:
- Minimum area: 80
- Merge ratio: 0.016
- Artifact cleaning: True

The configuration was selected after comparing 24 parameter
combinations on 35 real images.

Best digit-count matching result:
21 out of 35 images (60%).

## 4. CNN Recognition
The trained DigitCNN model predicts the class of each segmented
digit. The pipeline also records prediction confidence and
flags uncertain results for manual review.

## 5. Real Image Evaluation

- Total images: 35
- Successfully evaluated: 35
- Exact number matches: 15
- Exact number accuracy: 42.86%
- Digit-count accuracy: 60.00%
- Overall Character Error Rate (CER): 40.57%
- Images flagged for review: 16

Ground-truth labels were taken from the image filenames.

## 6. Output Files
- segmentation_results.csv
- segmentation_config_comparison.csv
- real_images_evaluation.csv
- annotated_real_images/

## 7. Limitations
Segmentation may split one handwritten digit into multiple regions
or combine neighboring digits. Therefore, correct digit count
does not necessarily guarantee correct digit boundaries.

Low-confidence predictions and incorrect results require manual review.

## 8. Future Improvements
- Improve artifact removal.
- Improve separation of touching digits.
- Test more segmentation parameters.
- Evaluate performance across different handwriting styles.
- Add more real handwritten sample
Generated on: 2026-12-03
