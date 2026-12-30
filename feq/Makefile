CC ?= clang
UNAME_S := $(shell uname -s 2>/dev/null || echo Windows_NT)
ARCH ?= $(shell uname -m 2>/dev/null || echo x86_64)

# Auto-detect ISA & GPU backends (override via ARCH=arm64, SCALAR=1, USE_METAL=0, USE_CUDA=1, USE_ROCM=1).
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -D_GNU_SOURCE -D_XOPEN_SOURCE=700 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64
LDFLAGS ?= -lm

ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring Windows_NT,$(UNAME_S)))
  EXE := .exe
  LDFLAGS += -lpsapi
else
  EXE :=
  CFLAGS += -pthread
  LDFLAGS += -pthread
endif

ifeq ($(SCALAR),1)
  CFLAGS += -DQMXY_FORCE_SCALAR
else ifneq (,$(filter x86_64 amd64,$(ARCH)))
  ifeq ($(UNAME_S),Darwin)
    HAS_AVX2 := $(shell sysctl -n hw.optional.avx2_0 2>/dev/null || echo 0)
  else ifeq ($(UNAME_S),Linux)
    HAS_AVX2 := $(shell grep -qw avx2 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
  else
    HAS_AVX2 := 1
  endif
  ifeq ($(HAS_AVX2),1)
    CFLAGS += -march=native -mavx2 -mfma -mf16c
  else
    CFLAGS += -DQMXY_FORCE_SCALAR
  endif
else ifeq ($(ARCH),arm64)
  ifeq ($(UNAME_S),Darwin)
    CFLAGS += -arch arm64 -DQMXY_USE_ACCELERATE
    LDFLAGS += -arch arm64 -framework Accelerate
  else
    CFLAGS += -march=armv8-a+fp+simd
  endif
else ifeq ($(ARCH),aarch64)
  CFLAGS += -march=armv8-a+fp+simd
else
  CFLAGS += -DQMXY_FORCE_SCALAR
endif

# GPU backend auto-detection (Metal on macOS, CUDA if nvcc found, ROCm/HIP if hipcc found)
NVCC := $(shell command -v nvcc 2>/dev/null)
HIPCC := $(shell command -v hipcc 2>/dev/null)

ifeq ($(UNAME_S),Darwin)
  USE_METAL ?= 1
else
  USE_METAL ?= 0
endif

CUDA_HOME ?= /usr/local/cuda
ROCM_HOME ?= /opt/rocm

ifeq ($(USE_CUDA),1)
  GPU_OBJ := qmxy_gpu_cuda.o
  GPU_BUILD := nvcc
  LDFLAGS += -L$(CUDA_HOME)/lib64 $(if $(EXE),,-Wl,-rpath,$(CUDA_HOME)/lib64) -lcudart -lstdc++
else ifeq ($(USE_ROCM),1)
  GPU_OBJ := qmxy_gpu_hip.o
  GPU_BUILD := hipcc
  LDFLAGS += -L$(ROCM_HOME)/lib $(if $(EXE),,-Wl,-rpath,$(ROCM_HOME)/lib) -lamdhip64 -lstdc++
else ifeq ($(USE_METAL),1)
  GPU_OBJ := qmxy_metal.o
  LDFLAGS += -framework Metal -framework Foundation
else ifneq ($(NVCC),)
  GPU_OBJ := qmxy_gpu_cuda.o
  GPU_BUILD := nvcc
  LDFLAGS += -L$(CUDA_HOME)/lib64 $(if $(EXE),,-Wl,-rpath,$(CUDA_HOME)/lib64) -lcudart -lstdc++
else ifneq ($(HIPCC),)
  GPU_OBJ := qmxy_gpu_hip.o
  GPU_BUILD := hipcc
  LDFLAGS += -L$(ROCM_HOME)/lib $(if $(EXE),,-Wl,-rpath,$(ROCM_HOME)/lib) -lamdhip64 -lstdc++
else
  GPU_OBJ := qmxy_gpu_stub.o
endif

CORE_SRCS := qmxy_kernels.c qmxy_ops.c qmxy_vision.c
HDRS := qmxy_platform.h qmxy_kernels.h qmxy_ops.h qmxy_vision.h qmxy_f16_compat.h qmxy_gpu.h qmxy_gpu_compat.h qmxy_kernels_portable.c qmxy_dflash2.h
TARGETS := qmxy_qwen4_256$(EXE) qmxy_muse_glimmer_30b$(EXE) qmxy_tune$(EXE)

.PHONY: all clean info

all: info $(TARGETS)

info:
	@echo "Building Qwen4-35b-a3b-Anywhere | OS=$(UNAME_S) ARCH=$(ARCH) CC=$(CC) GPU_OBJ=$(GPU_OBJ) SCALAR=$(SCALAR)"

qmxy_metal.o: qmxy_metal.m qmxy_gpu.h
	$(CC) $(filter-out -mavx2 -mfma -mf16c -march=native -std=c11,$(CFLAGS)) -fobjc-arc -c qmxy_metal.m -o $@

qmxy_gpu_cuda.o: qmxy_gpu_cuda.cu qmxy_gpu.h qmxy_gpu_compat.h
	nvcc -O3 $(NVCC_ARCH) -Xcompiler -fPIC -c qmxy_gpu_cuda.cu -o $@

qmxy_gpu_hip.o: qmxy_gpu_cuda.cu qmxy_gpu.h qmxy_gpu_compat.h
	hipcc -O3 -DQMXY_USE_HIP -fPIC -c qmxy_gpu_cuda.cu -o $@

qmxy_gpu_stub.o: qmxy_gpu_stub.c qmxy_gpu.h
	$(CC) $(CFLAGS) -c qmxy_gpu_stub.c -o $@

qmxy_qwen4_256$(EXE): qmxy_qwen4_256.c $(CORE_SRCS) $(GPU_OBJ) $(HDRS)
	$(CC) $(CFLAGS) $(CFLAGS_EXTRA) qmxy_qwen4_256.c $(CORE_SRCS) $(GPU_OBJ) -o $@ $(LDFLAGS)

qmxy_muse_glimmer_30b$(EXE): qmxy_muse_glimmer_30b.c $(CORE_SRCS) $(GPU_OBJ) $(HDRS)
	$(CC) $(CFLAGS) $(CFLAGS_EXTRA) qmxy_muse_glimmer_30b.c $(CORE_SRCS) $(GPU_OBJ) -o $@ $(LDFLAGS)

qmxy_tune$(EXE): qmxy_tune.c $(CORE_SRCS) $(GPU_OBJ) $(HDRS)
	$(CC) $(CFLAGS) $(CFLAGS_EXTRA) qmxy_tune.c $(CORE_SRCS) $(GPU_OBJ) -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGETS) *.o
