# Longitudinal Brain Segmentation with Temporal Consistency for Neurodegenerative Analysis
In this work, we introduce two novel temporal consistency loss functions for longitudinal brain segmentation: a volume-based loss (VL) that promotes consistent volume trajectories without population-level normalization and a signed distance field (SDF) loss that enforces expected structural shrinkage without relying on age or time intervals. Unlike prior methods, our framework handles variable gaps between timepoints, making it more applicable to real-world clinical data. The paper was accepted into the Learning with Longitudinal Medical Images and Data MICCAI 2025 Workshop.

# The Codes

###  CFSegNet 
The folder contains my implementation of the CFSegNet (Wei et al., 2021). It is important to note that we provided the reimplementation of the CFSegNet model, as the original paper did not provide any code. We changed the baseline model. The is the modified version where the SC loss has been adapted to handle multiple time points.

```bibtex
@inproceedings{CFSegNet,
  author    = {Wei, J. and Shi, F. and Cui, Z. and Pan, Y. and Xia, Y. and Shen, D.},
  title     = {Consistent Segmentation of Longitudinal Brain MR Images with Spatio-Temporal Constrained Networks},
  booktitle = {MICCAI 2021},
  pages     = {89--98},
  publisher = {Springer},
  address   = {Cham},
  year      = {2021}
}
```

###  Ours 
The folder contains our implementation of the proposed model with the new intorduced VL and SDF loss.

The citation for this work is given below:

```bibtex
@inproceedings{10.1007/978-3-032-16128-4_8,
  author = {Adilina, Sheikh and Lebrat, Leo and McMahon, Katie and Fookes, Clinton and Bourgeat, Pierrick},
  title = {Longitudinal Brain Segmentation with Temporal Consistency for Neurodegenerative Analysis},
  year = {2026},
  isbn = {978-3-032-16127-7},
  publisher = {Springer-Verlag},
  address = {Berlin, Heidelberg},
  url = {https://doi.org/10.1007/978-3-032-16128-4_8},
  doi = {10.1007/978-3-032-16128-4_8},
  booktitle = {Learning with Longitudinal Medical Images and Data: First International Workshop, LMID 2025, Held in Conjunction with MICCAI 2025, Daejeon, South Korea, September 27, 2025, Proceedings},
  pages = {80–90},
  numpages = {11}
}
```


