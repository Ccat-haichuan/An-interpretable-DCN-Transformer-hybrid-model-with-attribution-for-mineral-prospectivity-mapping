An interpretable DCN-Transformer hybrid model with attribution for mineral prospectivity mapping
---------------------
This codebase implements a mineral prospectivity mapping workflow using geochemical and geological raster data. It includes data preparation, convolutional and Transformer-based model comparisons, attribution-guided DCN-Transformer modeling, spatial cross-validation, and study-area prediction. DeepLIFT factor contributions guide model attention and provide factor-level explanations. Grad-CAM and Transformer attention visualizations provide complementary spatial interpretations of model responses.

Environment
---------------------
The code was developed and tested with:

- Python 3.9.13
- PyTorch 2.8.0
- CUDA 11.8 or 12.1

Use PyTorch and torchvision builds that are compatible with each other and with the installed CUDA version. DCNv2 uses `torchvision.ops.DeformConv2d`.

Requirements
---------------------
Core dependencies:

```text
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.23.0
scikit-learn>=1.2.0
scipy>=1.9.0
opencv-python>=4.7.0
joblib>=1.2.0
matplotlib>=3.6.0
pandas>=1.5.0
tqdm>=4.64.0
Pillow>=9.4.0
einops>=0.6.0
captum>=0.6.0
```

`rasterio` and `pyproj` are optional dependencies for georeferenced raster handling and coordinate transformation in study-area visualization.

Data Preparation
---------------------
- `data_preparation.py` combines geochemical and geological raster layers into a 42-channel data cube, extracts 9×9 windows around labeled locations, creates expanded training and validation samples, and saves the corresponding arrays.

Model Architecture
---------------------
- `CNN.py` defines the standard convolutional neural network baseline.
- `DCN.py` defines a deformable convolutional network baseline using DCNv2 blocks.
- `Transformer.py` defines the Transformer-only comparison model with an input projection layer.
- `CNN_Transformer.py` combines standard convolutional feature extraction with a Transformer encoder.
- `DCN_Transformer.py` combines deformable convolutional feature extraction with a Transformer encoder.
- `Attribution_Guided_CNN_Transformer.py` defines the attribution-guided CNN-Transformer model.
- `Attribution_Guided_DCN_Transformer.py` defines the main attribution-guided DCN-Transformer model.
- `attribution_guided_model.py` implements factor-level DeepLIFT branches, attribution-guided attention, feature fusion, and model construction functions.
- `dcnv2_model.py` implements deformable convolutional layers and feature extraction blocks.
- `Dense_transformers.py` implements Transformer encoders, attention and fusion modules, and shared model training, validation, checkpointing, and study-area prediction functions.

Model Evaluation
---------------------
- `spatial_grouped_fivefold_cv.py` trains and evaluates seven model variants using repeated, spatially grouped five-fold cross-validation. It performs inner-fold epoch selection, training-window augmentation, fold-specific scaling, test-time augmentation, classification metric calculation, and model-component diagnostics.

Interpretation and Visualization
---------------------
- `visualize_deeplift_deposits.py` calculates factor-level DeepLIFT contributions for known deposit locations and produces deposit-specific contribution plots and summary tables.
- `visualize_deeplift_global.py` aggregates factor-level DeepLIFT contributions across valid study-area windows and produces global rankings and beeswarm plots.
- `visualize_deeplift_global_attribution.py` accumulates DeepLIFT contributions spatially across valid study-area windows and generates channel-wise attribution maps and summary tables.
- `visualize_gradcam_deposits.py` calculates and visualizes Grad-CAM responses for known deposit windows.
- `visualize_gradcam_study_area.py` generates study-area Grad-CAM maps, mineralization probability maps, combined visualizations, and spatial result tables.
- `visualize_transformer_attention.py` aggregates Transformer attention across layers and heads and maps received attention over the study area.
