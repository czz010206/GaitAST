# GaitAST: Adaptive Spatio-Temporal Feature Purification for Robust Gait Recognition

> **🔥 Note:** This repository is the official PyTorch implementation of **GaitAST**. The complete source code, pre-trained models, and training scripts will be fully released here immediately upon the acceptance of our paper in *The Visual Computer*. Stay tuned!

## 📖 Abstract
Gait recognition aims to identify individuals from walking patterns, but remains challenging in unconstrained scenarios due to appearance variations (e.g., heavy coats, carrying bags). To address this, we propose **GaitAST**, an end-to-end Adaptive Spatio-Temporal framework. Instead of rigid pooling and static spatial segmentation, GaitAST introduces a "Capture-and-Refine" synergy. It utilizes the Adaptive Long Short-Term Temporal Context (ALSTC) module to extract hierarchical temporal dynamics and suppress noisy frames. Subsequently, a Channel-wise Adaptive Pooling (CAP) mechanism acts as a semantic purifier, dynamically balancing salient motion and stable structure. 

## 🚀 Coming Soon
- [ ] Training code for CASIA-B and Gait3D datasets.
- [ ] Inference scripts and evaluation protocols.
- [ ] Pre-trained models (yielding 92.6% on CASIA-B CL and 59.6% Rank-1 on Gait3D).
