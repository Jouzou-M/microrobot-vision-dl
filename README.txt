================================================================================
DEEP LEARNING PROJECT - MICROROBOT POSE CLASSIFICATION & DEPTH ESTIMATION
================================================================================

PROJECT OVERVIEW
----------------
This project implements deep learning models for:
1. Pose Classification (Pitch and Roll angles)
2. Depth Estimation from microscopy images
3. Hyperparameter optimization using Optuna

The project includes three model architectures:
- SimpleCNN (custom architecture)
- ResNet18 (transfer learning)
- MobileNetV2 (transfer learning)

================================================================================
SYSTEM REQUIREMENTS
================================================================================

Python Version:
- Python 3.8 or higher (Tested on Python 3.11)

Hardware:
- GPU with CUDA support recommended
- Minimum 8GB RAM
- ~2GB free disk space for datasets and models

================================================================================
INSTALLATION INSTRUCTIONS
================================================================================

STEP 1: Install Python Dependencies
------------------------------------
The following packages are required. Install them using pip:

Core Deep Learning & Computer Vision:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python

Data Science & Visualization:
pip install pandas
pip install numpy
pip install matplotlib
pip install seaborn
pip install scikit-learn

Utilities:
pip install tqdm
pip install jupyter
pip install ipykernel

Hyperparameter Optimization:
pip install optuna

ALTERNATIVE: Install all at once
---------------------------------
You can install all dependencies with these commands:

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install pandas matplotlib scikit-learn jupyter ipykernel opencv-python tqdm seaborn optuna

NOTE: If you don't have CUDA/GPU, use this for PyTorch instead:
pip install torch torchvision torchaudio

================================================================================
DATASET SETUP
================================================================================

The script expects the following dataset structure:

Dataset/
├── train_depth/
│   ├── img_0001.png
│   ├── img_0002.png
│   └── ...
├── test_depth/
│   ├── img_0001.png
│   ├── img_0002.png
│   └── ...
├── train.csv
└── test.csv

CSV File Format:
- train.csv: Contains columns [filename, pitch, roll, depth]
- test.csv: Contains columns [filename, pitch, roll, depth]

Make sure the dataset folder is accessible from the notebook directory.

================================================================================
RUNNING THE PROJECT
================================================================================

STEP 1: Launch Jupyter Notebook
--------------------------------
jupyter notebook

STEP 2: Open the Project Script
--------------------------------
Navigate to and open: "Project Script.ipynb"

STEP 3: Run All Cells
---------------------
Execute cells sequentially from top to bottom, or use:
Cell > Run All

The notebook is organized into the following sections:

1. Data Loading and Exploration
   - Loads train.csv and test.csv
   - Visualizes sample images
   - Analyzes label distributions

2. Task 2: Pose Classification
   - Trains SimpleCNN, ResNet18, MobileNetV2
   - Evaluates classification accuracy for pitch and roll
   - Generates confusion matrices

3. Task 3: Depth Estimation
   - Trains models for depth regression
   - Evaluates using RMSE and R² metrics
   - Visualizes prediction errors

4. Task 4: Hyperparameter Tuning (Optional)
   - Uses Optuna for hyperparameter optimization
   - Trains optimized SimpleCNN model
   - Compares results

================================================================================
EXPECTED OUTPUTS
================================================================================

The notebook will generate:

Saved Images:
- sample_images.png (example dataset images)
- label_distribution.png (data distribution plots)
- confusion_pitch.png (pitch classification confusion matrix)
- confusion_roll.png (roll classification confusion matrix)
- depth_errors.png (depth estimation error visualization)
- training_curves.png (training loss and validation accuracy)

Model Files:
- simplecnn_model.pth
- resnet18_model.pth
- mobilenet_model.pth
- optimized_simplecnn_model.pth

Performance Metrics (displayed in notebook):
- Classification accuracies for pitch and roll
- Depth estimation RMSE and R² scores
- Hyperparameter optimization results

================================================================================
EXECUTION TIME ESTIMATES
================================================================================

Approximate runtime (with GPU):
- Data loading and exploration: 2-3 minutes
- Task 2 (Pose Classification): 10-15 minutes per model
- Task 3 (Depth Estimation): 10-15 minutes per model
- Task 4 (Hyperparameter Tuning): 30-60 minutes

Total: ~2-3 hours for complete execution

Without GPU: Expect 3-5x longer execution time

================================================================================
TROUBLESHOOTING
================================================================================

Issue: "ModuleNotFoundError: No module named 'torch'"
Solution: Reinstall PyTorch using the installation command above

Issue: "CUDA not available" or GPU not detected
Solution: The script will automatically use CPU. You can verify with:
  import torch
  print(torch.cuda.is_available())

Issue: "FileNotFoundError" for dataset
Solution: Verify dataset path in the notebook matches your actual directory structure

Issue: Out of memory errors
Solution: Reduce batch_size in the training sections (default is typically 32 or 64)

Issue: Matplotlib figures not displaying
Solution: Ensure you're running in Jupyter Notebook (not JupyterLab or VS Code)
          or add %matplotlib inline at the top of plotting cells

================================================================================
PACKAGE VERSIONS (Reference)
================================================================================

Key dependencies used during development:
- PyTorch: 2.x with CUDA 12.1 support
- OpenCV: 4.x
- NumPy: 1.x
- Pandas: 2.x
- Matplotlib: 3.x
- Scikit-learn: 1.x
- Seaborn: 0.12+
- Optuna: 3.x
- tqdm: 4.x

Note: The script should work with newer versions, but if you encounter
compatibility issues, try installing the specific versions listed above.

================================================================================
END OF README
================================================================================
