# Model Choice Justification

We chose a 3D U-Net with encoder channels (32, 64, 128, 256), two residual units per block, and three downsampling stages. My though was that since the heart is anatomically large and has strong contrast boundaries, which means a moderate size encoder would likely be able to extract features for segmentation well. We have a U-Net that is much smaller than TotalSegmentator and can process a scan in under 2 seconds on an MPS M4 Macbook Pro, whereas TotalSegmentator takes around 50 seconds or more. I trained the network with DiceCELoss (equal Dice and cross-entropy weightings), considering the target region is a modereate fraction of the image. I used the Adam optimizer with cosine annealing and beginning LR of 5e-4 for training stability. 

## Results
The results after training for 250 epochs are as follows: 

Best val dice: dice=0.8455

Test results:
  * scans:       8 
  * mean dice:   0.9362 
  * median dice: 0.9426
  * min dice:    0.8806
  * model avg:   2.228s
  * TS avg:      80.37s
  * speedup:     36.1x

Example slices: 
![](example_slices.png)
