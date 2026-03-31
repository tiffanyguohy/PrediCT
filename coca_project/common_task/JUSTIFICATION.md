# Preprocessing Pipeline Justifications

## Preprocessing and HU Window Choicea

The Images are saves in raw Hounsfield Units after resampling, and there is no intensity clipping at the preprocessing stage. As a result, the on-disk data can be reused across different tasks without reprocessing it. The HU windowing is applied in the data loader by mapping [-100,1000] HU to [0,1], which would be enough to cover the soft-tissue context as well as the full calcium range for the model to be able to differentiate. It cuts off some of the very dense structures and the scanner artifacts. The samples are sampled to 0.7 x 0.7 x 3.0 mm. This has the effect of keeping enough resolution but also reduces some resolution of the z-axis to reduce the memory pressure during training of the 3D models, which we will need in project 1. 

## Data Loading, Augmentation, and Handling Class Imbalance

Since the full volumes would not fit in the GPU memory, we train on 128x128x32 patches. I tried to address the problem of class imbalance by having the training use all calcium-positive scans with only 10% of negatives to avoid having the model flooded with easy background examples. In addition, on the patch level, with have `RandCropByPosNegLabeld` with a 2:1 positive bias to make sure most crops land on or near calcium. I applied some very mild augmentations such as flips, rotations, and small amount of noise. The 70/15/15 train/val/test split is stratified by calcium presence, defined as having at least one positive voxel in the final resampled mask. The val and test sets are not subsampled. 

