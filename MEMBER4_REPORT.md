\# MEMBER 4 - MODEL INTEGRATION AND FLASK APPLICATION



\## 1. Objective

Integrated U-Net segmentation and EfficientNetB0 classification models into a Flask web application for retinal fundus image analysis.



\## 2. Implementation

\- Developed Flask application (app.py).

\- Implemented retinal image upload.

\- Integrated U-Net for optic cup and disc segmentation.

\- Implemented vertical Cup-to-Disc Ratio (CDR) calculation.

\- Integrated EfficientNetB0 for glaucoma classification.

\- Implemented separate preprocessing for both models.

\- Displayed uploaded image, segmentation mask, CDR and classification results.



\## 3. Models

\- U-Net: unet\_refuge\_improved.keras

\- EfficientNetB0: efficientnetb0\_glaucoma.keras



\## 4. Preprocessing

\- Classification input: 224x224 RGB.

\- U-Net input: 256x256 RGB.

\- U-Net input normalized to \[0, 1].

\- EfficientNetB0 input uses \[0, 255] because of built-in rescaling.



\## 5. Testing

\- Classification dataset integrity checks passed.

\- U-Net dataset integrity checks passed.

\- 1,200 image-mask filename pairs matched.

\- Synthetic CDR test passed (expected 0.40, actual 0.40).

\- Flask syntax check passed.

\- Both trained models loaded successfully.

\- Flask upload and result display tested.



\## 6. Limitations

\- Models are experimental and not clinically validated.

\- Segmentation performance varies across test images.

\- CDR accuracy depends on segmentation quality.

\- Higher image brightness was associated with lower segmentation performance in the test dataset. This does not establish causation.

\- Outputs must not be treated as medical diagnoses.



\## 7. Conclusion

The U-Net and EfficientNetB0 models were integrated into a Flask application. The application accepts retinal fundus images and displays segmentation, CDR and classification outputs. Further validation is required before clinical use.

