# AlphaEarth Foundations plus linear SVM · western Nepal 2022

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.

2022 annual 10 m embeddings were averaged on the fixed 30 m grid and normalized to unit length. The model trained on 344,064 randomly selected labeled pixels across all 84 training tiles (up to 4,096 pixels per tile). We selected C=1 on the original 30 source validation tiles. All 75 fixed test tiles and their original valid pixels were scored using the standard zero SVM margin cutoff.

| Local Nepal model | Forest IoU |
|---|---:|
| AlphaEarth + linear SVM | 88.89% |
| U-Net | 87.99% |
| U-Net+SE | 87.96% |
| U-Net+MFF+SE | 87.77% |
| SegFormer B3 | 85.32% |
| Prithvi | 80.93% |
| VMamba-Tiny | 78.75% |

District-macro Forest precision **92.89%**, recall **95.27%**, accuracy **93.18%**. Forest IoU with Other Wooded Land masked was **90.93%**.

AlphaEarth combines additional satellite sources and annual observations. This is a comparison of complete mapping systems. The 2015 KP archive cannot be scored with public AlphaEarth annual embeddings, which begin in 2017, and lacks verified tile footprints.
