Basic structure of CUDA program

1. allocate host memory (cpu)
2. allocate device memory (gpu)
3. transfer inputs (cpu -> gpu)
4. configure execution geometry
5. launch kernel
6. synchronize
7. transfer outputs
8. verify correctness
9. release resources