# Reading a microrobot's pose and depth from a microscope

Deep Learning project, MSc AI, Imperial College London (January 2026). The full report is in [`Report.pdf`](Report.pdf) (6 pages).

Optical microrobots are moved around with laser light, for example to handle single cells. To steer one automatically you need to know which way it is tilted and how far it is from the focal plane, from a single, blurry, low-contrast image.

I compared three neural networks on 2,000 microscope images: a small network built from scratch, and two that were first trained on everyday photos (**transfer learning**).

## Results on the held-out test set (400 images)

| Model | Pitch accuracy | Roll accuracy | Combined | Depth error (RMSE) | Depth R² |
|---|---:|---:|---:|---:|---:|
| SimpleCNN (from scratch) | 95.00% | 97.75% | 96.38% | 0.0620 | 0.9615 |
| **ResNet18** (transfer) | 99.75% | 99.50% | **99.63%** | 0.0506 | 0.9744 |
| **MobileNetV2** (transfer) | 97.25% | 97.75% | 97.50% | **0.0453** | **0.9795** |

Pitch has 18 possible angles and roll has 7. Combined is the average of the two. Depth is scaled from 0 to 1.

- **The best model depends on the task.** ResNet18 is best at angles; the much smaller MobileNetV2 is best at depth.
- **Tuning beat a bigger model.** Fifteen automatic search trials (Optuna) cut the small network's depth error by 24%, from 0.0620 to 0.0473, ahead of ResNet18.
- **Where it fails:** mistakes fall between neighbouring angles, and at the extremes of depth, where defocus blurs the image.

## Run it

```bash
pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn opencv-python tqdm jupyter optuna
jupyter notebook "Project Script.ipynb"
```

The notebook expects a `Dataset/` folder with `train_depth/`, `test_depth/`, `train.csv` and `test.csv` (columns: filename, pitch, roll, depth). The images are course data and are not included.

Dataset and benchmark: Wei and Zhang, *A Dataset and Benchmarks for Deep Learning-Based Optical Microrobot Pose and Depth Perception*, arXiv:2505.18303.
