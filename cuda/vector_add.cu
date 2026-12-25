#include <iostream>
#include <vector>
#include <cuda_runtime.h> 

// device code, gpu computation
__global__ void vectorAdd(
  const float* A,
  const float* B,
  float* C,
  int N
){
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i < N){
    C[i] = A[i] + B[i];
  }
}

int main(){
  // allocate and initialize cpu memory
  const int N = 1000000;
  const size_t bytes = N * sizeof(float);

  std::vector<float> A(N);
  std::vector<float> B(N);
  std::vector<float> C(N);

  for (int i=0; i<N; i++){
    A[i] = static_cast<float>(i);
    B[i] = 2.0f * i;
  }

  // allocate gpu memory; it doesn't automatically initialize it with values in CPU vectors, 
  // so we need to do it manually
  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;

  cudaMalloc(&d_A, bytes);
  cudaMalloc(&d_B, bytes);
  cudaMalloc(&d_C, bytes);

  // transfer data to gpu
  cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice);

  // launch kernel
  const int threads = 256; // threads per block
  const int blocks = (N + threads - 1) / threads; // blocks per grid, B = ceil(N/T)

  // execute
  vectorAdd<<<blocks, threads>>>(d_A, d_B, d_C, N);

  cudaDeviceSynchronize();

  // transfer data back to cpu
  cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

  // verify correctness
  for (int i=0; i<N; i++){
    if (std::abs(C[i] - (A[i] + B[i])) > 1e-5){
      std::cout << "Error at index " << i << std::endl;
    }
  }

  // release gpu memory
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return 0;
}
