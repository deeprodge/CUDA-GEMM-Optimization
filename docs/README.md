# GEMM Kernel Project Study Guide

This study guide is split into short modules so you can skim or drill down as needed before an interview. Start with the primer if CUDA/C++ feels new, then follow the execution flow from host setup through kernel variants, autotuning, and profiling.

| Section | Focus |
| --- | --- |
| [01_cuda_cpp_primer.md](01_cuda_cpp_primer.md) | Syntax crash course for the CUDA/C++ used in this repo |
| [02_project_structure.md](02_project_structure.md) | How the project builds, runs, and which file owns which responsibility |
| [03_kernel_walkthrough.md](03_kernel_walkthrough.md) | Detailed line-by-line walkthrough of every GEMM kernel |
| [04_supporting_code.md](04_supporting_code.md) | Host utilities, runner logic, timing, and matrix validation |
| [05_autotuning_profiling.md](05_autotuning_profiling.md) | Autotuning script, profiling workflow, and interpreting the metrics |
| [06_interview_prep.md](06_interview_prep.md) | Talking points, likely questions, and how to explain your optimizations |

All sections cross-reference the exact files and line numbers from the codebase so you can jump straight to the implementation while studying.