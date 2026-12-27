# Measured Benchmark Summary

Source CSV: `rtx-3050-tuning.csv`. Device(s): NVIDIA GeForce RTX 3050 6GB Laptop GPU.
All table entries below come from successful, cuBLAS-validated measurements; charts contain measured rows only.

| Shape (M x N x K) | Kernel | Median (us) | Mean (us) | Min (us) | Std dev (us) | TFLOP/s | Speedup vs naive | Max abs error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 512x512x512 | naive | 595.968 | 595.149 | 589.824 | 3.133 | 0.45042 | 1.000x | 3.24249e-05 |
| 512x512x512 | register | 148.480 | 157.850 | 147.456 | 19.769 | 1.80789 | 4.014x | 3.24249e-05 |
| 512x512x512 | register_128x64x16_t4x4 | 200.704 | 203.763 | 198.656 | 5.110 | 1.33747 | 2.969x | 3.24249e-05 |
| 512x512x512 | register_32x32x8_t2x2 | 238.592 | 239.002 | 233.472 | 4.872 | 1.12508 | 2.498x | 3.24249e-05 |
| 512x512x512 | register_32x64x16_t2x4 | 168.960 | 170.118 | 166.784 | 3.209 | 1.58875 | 3.527x | 3.24249e-05 |
| 512x512x512 | register_64x32x16_t4x2 | 154.624 | 167.494 | 152.576 | 25.798 | 1.73605 | 3.854x | 3.24249e-05 |
| 512x512x512 | register_64x64x32_t4x4 | 142.304 | 149.254 | 140.288 | 13.559 | 1.88635 | 4.188x | 3.24249e-05 |
| 1024x1024x1024 | naive | 4602.880 | 4604.096 | 4600.832 | 3.775 | 0.46655 | 1.000x | 6.86646e-05 |
| 1024x1024x1024 | register | 841.664 | 849.293 | 838.656 | 17.761 | 2.55147 | 5.469x | 6.86646e-05 |
| 1024x1024x1024 | register_128x64x16_t4x4 | 1381.376 | 1393.254 | 1378.304 | 17.684 | 1.55460 | 3.332x | 6.86646e-05 |
| 1024x1024x1024 | register_32x32x8_t2x2 | 1787.904 | 1795.072 | 1784.832 | 13.662 | 1.20112 | 2.574x | 6.86646e-05 |
| 1024x1024x1024 | register_32x64x16_t2x4 | 1134.592 | 1136.627 | 1128.448 | 6.510 | 1.89274 | 4.057x | 6.86646e-05 |
| 1024x1024x1024 | register_64x32x16_t4x2 | 1027.648 | 1017.562 | 997.376 | 16.739 | 2.08971 | 4.479x | 6.86646e-05 |
| 1024x1024x1024 | register_64x64x32_t4x4 | 805.888 | 816.934 | 803.776 | 14.997 | 2.66474 | 5.712x | 6.86646e-05 |

Latency chart: `performance.svg`. Relative speedup chart: `speedup.svg`.
Speedup uses the measured naive median for the same shape; if a kernel or naive row is absent, the chart leaves that cell blank.
