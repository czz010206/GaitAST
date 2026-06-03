# GaitAST: Adaptive Spatio-Temporal Feature Purification for Robust Gait Recognition

> 🔥 **Update for Peer Review:** This repository is the official PyTorch implementation of **GaitAST**. To support the peer review process, we have initially released the core implementations of our proposed modules (`modules.py` & `baseline.py`), including the CAP and ALSTC structures. The complete training pipeline, data loaders, and pre-trained weights will be fully released here immediately upon the acceptance of our paper in *The Visual Computer*. Stay tuned!

## 📖 Abstract
Gait recognition aims to identify individuals from walking patterns, but remains challenging in unconstrained scenarios due to appearance variations (e.g., heavy coats, carrying bags). To address this, we propose **GaitAST**, an end-to-end Adaptive Spatio-Temporal framework. Instead of rigid pooling and static spatial segmentation, GaitAST introduces a "Capture-and-Refine" synergy. It utilizes the Adaptive Long Short-Term Temporal Context (ALSTC) module to extract hierarchical temporal dynamics and suppress noisy frames. Subsequently, a Channel-wise Adaptive Pooling (CAP) mechanism acts as a semantic purifier, dynamically balancing salient motion and stable structure. 

## 🚀 Currently Available
- [x] Core network architecture (`baseline.py`)
- [x] Channel-wise Adaptive Pooling (CAP) and MG-HPP implementations (`modules.py`)

## ⏳ Coming Soon (Upon Acceptance)
- [ ] Complete training and evaluation scripts for CASIA-B and Gait3D datasets.
- [ ] Data preprocessing protocols.
- [ ] Pre-trained models (yielding 92.6% on CASIA-B CL and 59.6% Rank-1 on Gait3D).

## 📖 Citation
If you find our work or this code useful in your research, please consider citing our manuscript currently under review at *The Visual Computer*:

```bibtex
@article{GaitAST2026,
  title={Adaptive Spatio-Temporal Feature Purification for Robust Gait Recognition under Appearance Variation},
  author={Cao, Zhenzhen and Huo, Hua and Li, Yunchang and Wang, Yake},
  journal={The Visual Computer},
  year={2026},
  note={Under Review}
}
