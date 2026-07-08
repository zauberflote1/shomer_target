# shomer_target

**P4P solver and tetrahedral target detection using Lie theory.**

`shomer_target` contains research code for detecting fixed tetrahedral visual targets and solving the associated Perspective-4-Point (P4P) pose-estimation problem. The method is based on the Lie-theoretic formulation developed in my PhD dissertation on visual-inertial navigation with fixed tetrahedral targets.

Fixed tetrahedral targets provide a compact non-coplanar landmark geometry for camera pose estimation. This makes them useful for robotics, navigation, and visual-inertial systems where reliable 6-DoF localization from known target geometry is required.

## Features

* Tetrahedral target detection
* P4P pose solving from known 3D target geometry
* Lie-theoretic rigid-body pose formulation
* Robotics and visual-inertial navigation focus
* Research implementation tied to the dissertation methodology

## PhD Dissertation

This repository is based on:

**Silva Cotta, Joao Leonardo**,
*Towards Visual Inertial Navigation with Fixed Tetrahedral Targets*
Florida Institute of Technology, 2025.
Theses and Dissertations, 1553.

https://repository.fit.edu/etd/1553

## Benchmark Suite

A benchmark suite can be added if there is interest. This includes synthetic pose-recovery tests, noise sensitivity analysis, runtime profiling, detection robustness experiments, and comparisons against standard PnP/P4P baselines.

## Citation

If you use this repository or build on this work, please cite the dissertation above.
