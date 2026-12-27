# Track B model and evaluation snapshot

Captured 2026-12-21T09:28:57-08:00. See [research handoff](../HANDOFF.md) for interpretation and next work.

Metrics use stitched stride 8. Accuracy and Forest IoU use cutoff 0.50. Transferred recall and realized FPR use the threshold fitted elsewhere for a 5% target. The ceiling is retrospective at 5% FPR. A dash indicates that the corresponding result was absent.

| Run | Training + quadrant | Stride 8 | Accuracy | Forest IoU | Transferred recall | Realized FPR | Recall ceiling |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [karak-unet-ms-s42](overnight-district-pilot/jobs/karak-unet-ms-s42/) | Complete | Complete | 88.03% | 36.27% | 16.85% | 0.45% | 47.23% |
| [karak-unetse-ms-s42](overnight-district-pilot/jobs/karak-unetse-ms-s42/) | Complete | Complete | 87.61% | 29.73% | 13.15% | 0.45% | 44.74% |
| [hangu-unet-ms-s42](overnight-district-pilot/jobs/hangu-unet-ms-s42/) | Complete | Complete | 83.50% | 12.41% | 19.47% | 1.33% | 33.92% |
| [hangu-unetse-ms-s42](overnight-district-pilot/jobs/hangu-unetse-ms-s42/) | Complete | Complete | 85.51% | 13.86% | 35.58% | 3.77% | 40.07% |
| [kohistan-unet-ms-s42](overnight-district-pilot/jobs/kohistan-unet-ms-s42/) | Complete | Complete | 83.72% | 57.45% | 46.41% | 4.06% | 52.10% |
| [kohistan-unetse-ms-s42](overnight-district-pilot/jobs/kohistan-unetse-ms-s42/) | Complete | Complete | 84.93% | 61.50% | 44.91% | 3.44% | 55.31% |
| [karak-unet-ms-s123](overnight-district-pilot/jobs/karak-unet-ms-s123/) | Complete | Complete | 87.05% | 32.98% | 10.03% | 0.27% | 41.89% |
| [karak-unetse-ms-s123](overnight-district-pilot/jobs/karak-unetse-ms-s123/) | Complete | Complete | 87.21% | 38.01% | 22.93% | 0.94% | 45.98% |
| [hangu-unet-ms-s123](overnight-district-pilot/jobs/hangu-unet-ms-s123/) | Complete | Complete | 81.89% | 12.58% | 38.99% | 4.63% | 40.52% |
| [hangu-unetse-ms-s123](overnight-district-pilot/jobs/hangu-unetse-ms-s123/) | Complete | Complete | 83.97% | 12.42% | 31.15% | 2.66% | 41.44% |
| [kohistan-unet-ms-s123](overnight-district-pilot/jobs/kohistan-unet-ms-s123/) | Complete | Complete | 83.63% | 58.21% | 40.11% | 3.15% | 51.78% |
| [kohistan-unetse-ms-s123](overnight-district-pilot/jobs/kohistan-unetse-ms-s123/) | Complete | Complete | 83.10% | 55.21% | 35.84% | 2.71% | 51.47% |
| [karak-unet-ms-s2024](overnight-district-pilot/jobs/karak-unet-ms-s2024/) | Complete | Complete | 88.60% | 35.25% | 14.85% | 0.36% | 49.27% |
| [karak-unetse-ms-s2024](overnight-district-pilot/jobs/karak-unetse-ms-s2024/) | Complete | Complete | 86.37% | 32.72% | 21.91% | 1.28% | 40.12% |
| [hangu-unet-ms-s2024](overnight-district-pilot/jobs/hangu-unet-ms-s2024/) | Complete | Complete | 83.12% | 12.62% | 36.64% | 5.20% | 36.16% |
| [hangu-unetse-ms-s2024](overnight-district-pilot/jobs/hangu-unetse-ms-s2024/) | Complete | Complete | 83.69% | 13.06% | 36.83% | 4.67% | 38.04% |
| [kohistan-unet-ms-s2024](overnight-district-pilot/jobs/kohistan-unet-ms-s2024/) | Complete | Complete | 84.43% | 60.66% | 50.80% | 4.53% | 53.55% |
| [kohistan-unetse-ms-s2024](overnight-district-pilot/jobs/kohistan-unetse-ms-s2024/) | Complete | Complete | 84.41% | 60.61% | 40.46% | 3.16% | 52.55% |
| [karak-unetmff-ms-s42](overnight-district-pilot/architecture-extension/jobs/karak-unetmff-ms-s42/) | Complete | Complete | 88.36% | 26.98% | 5.69% | 0.05% | 47.54% |
| [karak-unetmffse-ms-s42](overnight-district-pilot/architecture-extension/jobs/karak-unetmffse-ms-s42/) | Complete | Complete | 89.69% | 37.60% | 21.23% | 0.43% | 56.39% |
| [karak-customsegformer-ms-s42](overnight-district-pilot/architecture-extension/jobs/karak-customsegformer-ms-s42/) | Complete | Complete | 88.30% | 24.60% | 13.17% | 0.27% | 53.14% |
| [hangu-unetmff-ms-s42](overnight-district-pilot/architecture-extension/jobs/hangu-unetmff-ms-s42/) | Complete | Complete | 83.00% | 12.88% | 39.39% | 4.39% | 41.80% |
| [hangu-unetmffse-ms-s42](overnight-district-pilot/architecture-extension/jobs/hangu-unetmffse-ms-s42/) | Complete | Complete | 82.36% | 12.11% | 19.11% | 0.92% | 41.00% |
| [hangu-customsegformer-ms-s42](overnight-district-pilot/architecture-extension/jobs/hangu-customsegformer-ms-s42/) | Complete | Complete | 88.61% | 13.03% | 10.29% | 1.87% | 26.97% |
| [kohistan-unetmff-ms-s42](overnight-district-pilot/architecture-extension/jobs/kohistan-unetmff-ms-s42/) | Complete | Complete | 84.10% | 59.25% | 48.80% | 4.20% | 53.36% |
| [kohistan-unetmffse-ms-s42](overnight-district-pilot/architecture-extension/jobs/kohistan-unetmffse-ms-s42/) | Complete | Complete | 84.64% | 61.98% | 48.48% | 4.33% | 52.41% |
| [kohistan-customsegformer-ms-s42](overnight-district-pilot/architecture-extension/jobs/kohistan-customsegformer-ms-s42/) | Complete | Complete | 83.16% | 56.64% | 40.47% | 3.65% | 49.27% |
| [karak-unetmff-ms-s123](overnight-district-pilot/architecture-extension/jobs/karak-unetmff-ms-s123/) | Complete | Complete | 89.51% | 39.57% | 15.12% | 0.40% | 55.50% |
| [karak-unetmffse-ms-s123](overnight-district-pilot/architecture-extension/jobs/karak-unetmffse-ms-s123/) | Complete | Complete | 88.67% | 40.12% | 14.81% | 0.27% | 51.91% |
| [karak-customsegformer-ms-s123](overnight-district-pilot/architecture-extension/jobs/karak-customsegformer-ms-s123/) | Complete | Complete | 88.29% | 28.29% | 13.47% | 0.41% | 50.04% |
| [hangu-unetmff-ms-s123](overnight-district-pilot/architecture-extension/jobs/hangu-unetmff-ms-s123/) | Complete | Complete | 91.36% | 18.81% | 15.66% | 0.53% | 43.31% |
| [hangu-unetmffse-ms-s123](overnight-district-pilot/architecture-extension/jobs/hangu-unetmffse-ms-s123/) | Complete | Complete | 84.66% | 12.74% | 39.37% | 5.36% | 38.14% |
| [hangu-customsegformer-ms-s123](overnight-district-pilot/architecture-extension/jobs/hangu-customsegformer-ms-s123/) | Complete | Complete | 90.18% | 17.07% | 15.14% | 1.22% | 39.04% |
| [kohistan-unetmff-ms-s123](overnight-district-pilot/architecture-extension/jobs/kohistan-unetmff-ms-s123/) | Complete | Complete | 83.85% | 58.35% | 40.46% | 3.26% | 51.36% |
| [kohistan-unetmffse-ms-s123](overnight-district-pilot/architecture-extension/jobs/kohistan-unetmffse-ms-s123/) | Complete | Complete | 84.91% | 62.72% | 47.03% | 3.79% | 54.26% |
| [kohistan-customsegformer-ms-s123](overnight-district-pilot/architecture-extension/jobs/kohistan-customsegformer-ms-s123/) | Complete | Complete | 84.87% | 63.16% | 51.92% | 5.00% | 51.89% |
| [karak-unetmff-ms-s2024](overnight-district-pilot/architecture-extension/jobs/karak-unetmff-ms-s2024/) | Pending | Pending | — | — | — | — | — |
| karak-unetmffse-ms-s2024 | Pending | Pending | — | — | — | — | — |
| karak-customsegformer-ms-s2024 | Pending | Pending | — | — | — | — | — |
| hangu-unetmff-ms-s2024 | Pending | Pending | — | — | — | — | — |
| hangu-unetmffse-ms-s2024 | Pending | Pending | — | — | — | — | — |
| hangu-customsegformer-ms-s2024 | Pending | Pending | — | — | — | — | — |
| kohistan-unetmff-ms-s2024 | Pending | Pending | — | — | — | — | — |
| kohistan-unetmffse-ms-s2024 | Pending | Pending | — | — | — | — | — |
| kohistan-customsegformer-ms-s2024 | Pending | Pending | — | — | — | — | — |

The original pilot contains 18 completed jobs. At capture, the extension had 18 of 27 completed training/quadrant evaluations and 18 of 27 completed stitched evaluations. The status marked Karak UNet+MFF seed 2024 active, but no Python worker was detected and GPU compute was idle. A checkpoint exists and the log reached validation step 4,185. This documentation audit did not resume the queue.
