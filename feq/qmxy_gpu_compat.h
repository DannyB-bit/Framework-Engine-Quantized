#ifndef QMXY_GPU_COMPAT_H
#define QMXY_GPU_COMPAT_H

// Single-source CUDA / AMD ROCm HIP portability header.
// Compile with `nvcc -O3` for NVIDIA CUDA, or `hipcc -O3 -DQMXY_USE_HIP` for AMD ROCm.

#ifdef QMXY_USE_HIP
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
  #define GPU_BACKEND_NAME "ROCm/HIP"
  #define gpuError_t               hipError_t
  #define gpuSuccess               hipSuccess
  #define gpuDeviceProp            hipDeviceProp_t
  #define gpuGetDeviceCount        hipGetDeviceCount
  #define gpuGetDeviceProperties   hipGetDeviceProperties
  #define gpuMalloc                hipMalloc
  #define gpuFree                  hipFree
  #define gpuMemcpy                hipMemcpy
  #define gpuMemcpyHostToDevice    hipMemcpyHostToDevice
  #define gpuMemcpyDeviceToHost    hipMemcpyDeviceToHost
  #define gpuDeviceSynchronize     hipDeviceSynchronize
  #define gpuGetLastError          hipGetLastError
  #define gpuGetErrorString        hipGetErrorString
  #define gpuEvent_t               hipEvent_t
  #define gpuEventCreate           hipEventCreate
  #define gpuEventDestroy          hipEventDestroy
  #define gpuEventRecord           hipEventRecord
  #define gpuEventSynchronize      hipEventSynchronize
  #define gpuEventElapsedTime      hipEventElapsedTime
  #define gpuHalf2Float            __half2float
  #define gpuHalfBits(x)           (*reinterpret_cast<const __half *>(&(x)))
  #define gpuShflDown(val, off)    __shfl_down(val, off)
  #define gpuShflDown32(val, off)  __shfl_down(val, off, 32)
  #define GPU_WARP_SZ              warpSize
#else
  #include <cuda_runtime.h>
  #include <cuda_fp16.h>
  #define GPU_BACKEND_NAME "CUDA"
  #define gpuError_t               cudaError_t
  #define gpuSuccess               cudaSuccess
  #define gpuDeviceProp            cudaDeviceProp
  #define gpuGetDeviceCount        cudaGetDeviceCount
  #define gpuGetDeviceProperties   cudaGetDeviceProperties
  #define gpuMalloc                cudaMalloc
  #define gpuFree                  cudaFree
  #define gpuMemcpy                cudaMemcpy
  #define gpuMemcpyHostToDevice    cudaMemcpyHostToDevice
  #define gpuMemcpyDeviceToHost    cudaMemcpyDeviceToHost
  #define gpuDeviceSynchronize     cudaDeviceSynchronize
  #define gpuGetLastError          cudaGetLastError
  #define gpuGetErrorString        cudaGetErrorString
  #define gpuEvent_t               cudaEvent_t
  #define gpuEventCreate           cudaEventCreate
  #define gpuEventDestroy          cudaEventDestroy
  #define gpuEventRecord           cudaEventRecord
  #define gpuEventSynchronize      cudaEventSynchronize
  #define gpuEventElapsedTime      cudaEventElapsedTime
  #define gpuHalf2Float            __half2float
  #define gpuHalfBits(x)           (*reinterpret_cast<const __half *>(&(x)))
  #define gpuShflDown(val, off)    __shfl_down_sync(0xFFFFFFFFu, val, off)
  #define gpuShflDown32(val, off)  __shfl_down_sync(0xFFFFFFFFu, val, off, 32)
  #define GPU_WARP_SZ              32
#endif

#endif
