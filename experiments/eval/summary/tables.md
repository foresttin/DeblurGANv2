## Question B
| condition | model | PSNR | SSIM | LPIPS | mAP50-95 | mAP50 | gap closed |
|---|---|---|---|---|---|---|---|
| linear_mid | none (blurred) | 23.92 | 0.6722 | 0.4127 | 0.2173 | 0.3189 |  |
| linear_mid | pretrained | 25.73 | 0.7453 | 0.2681 | 0.3386 | 0.4826 | 68.9% |
| linear_mid | ft adv=0 | 25.07 | 0.7311 | 0.1866 | 0.3378 | 0.4839 | 68.5% |
| linear_mid | ft adv=0.01 | 25.08 | 0.7289 | 0.1779 | 0.3396 | 0.4844 | 69.5% |
| linear_mid | ft adv=0.1 | 24.32 | 0.6961 | 0.1799 | 0.3218 | 0.4634 | 59.4% |
| linear_strong | none (blurred) | 21.72 | 0.5758 | 0.5244 | 0.0871 | 0.1396 |  |
| linear_strong | pretrained | 23.57 | 0.6548 | 0.3571 | 0.2515 | 0.3720 | 53.7% |
| linear_strong | ft adv=0 | 22.93 | 0.6363 | 0.2595 | 0.2681 | 0.3967 | 59.1% |
| linear_strong | ft adv=0.01 | 22.93 | 0.6344 | 0.2529 | 0.2671 | 0.3937 | 58.8% |
| linear_strong | ft adv=0.1 | 22.40 | 0.5983 | 0.2468 | 0.2405 | 0.3566 | 50.1% |

## Question C
| level | blur | in training | mAP none | mAP pretrained | mAP ft | mAP gain | retention (mAP) | gap closed pre | gap closed ft | gap-closed gain | retention (gap closed) | PSNR gain | LPIPS gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mid | linear | yes | 0.2173 | 0.3386 | 0.3396 | 0.0010 |  | 68.9% | 69.5% | 0.6% |  | -0.65 | -0.0902 |
| mid | traj | no | 0.2983 | 0.3425 | 0.3425 | 0.0000 | 0.0% | 46.5% | 46.5% | 0.0% | 0.0% | -0.63 | -0.0991 |
| strong | linear | yes | 0.0871 | 0.2515 | 0.2671 | 0.0156 |  | 53.7% | 58.8% | 5.1% |  | -0.65 | -0.1042 |
| strong | traj | no | 0.1896 | 0.2419 | 0.2380 | -0.0039 | -25.0% | 25.7% | 23.8% | -1.9% | -37.6% | -0.85 | -0.1091 |
