#ifndef QMXY_PLATFORM_H
#define QMXY_PLATFORM_H

// Unified OS portability header for macOS, Linux, Android (Bionic/Termux/NDK), BSD, and Windows (_WIN32 MSVC/MinGW).
// Provides: file I/O (thread-safe positional pread), read-only mmap, aligned alloc/free,
//           monotonic clock, peak RSS, CPU count, and lightweight threads/mutex/condvar.
#ifndef _WIN32
  #if defined(__linux__) && !defined(_GNU_SOURCE)
    #define _GNU_SOURCE
  #endif
  #ifndef _POSIX_C_SOURCE
    #define _POSIX_C_SOURCE 200809L
  #endif
  #if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
    #define _DARWIN_C_SOURCE 1
  #endif
  #ifndef _FILE_OFFSET_BITS
    #define _FILE_OFFSET_BITS 64
  #endif
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <psapi.h>
  #include <malloc.h>
  #include <io.h>
  #ifdef _MSC_VER
    #pragma comment(lib, "psapi.lib")
    #define qmxy_strdup _strdup
  #else
    #define qmxy_strdup strdup
  #endif

  typedef HANDLE qmxy_fd_t;
  #define QMXY_INVALID_FD INVALID_HANDLE_VALUE
  static inline int qmxy_fd_valid(qmxy_fd_t fd) { return fd != INVALID_HANDLE_VALUE && fd != NULL; }
  typedef int64_t qmxy_off_t;

  static inline qmxy_fd_t qmxy_open_ro(const char *path, int nocache) {
      // FILE_FLAG_OVERLAPPED enables true concurrent NVMe pread() from multiple I/O threads on one HANDLE.
      DWORD flags = FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED;
      (void)nocache; // Use qmxy_open_ro_direct() for strictly 4 KiB-aligned expert packs.
      return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
  }
  static inline qmxy_fd_t qmxy_open_ro_direct(const char *path, int nocache) {
      DWORD flags = FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED;
      if (nocache) {
          HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                 flags | FILE_FLAG_NO_BUFFERING, NULL);
          if (h != INVALID_HANDLE_VALUE) return h;
      }
      return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
  }
  static inline double qmxy_avail_ram_mib(void) {
      MEMORYSTATUSEX ms;
      ms.dwLength = sizeof(ms);
      if (GlobalMemoryStatusEx(&ms)) {
          unsigned long long avail = (ms.ullAvailPhys < ms.ullAvailPageFile) ? ms.ullAvailPhys : ms.ullAvailPageFile;
          return (double)avail / 1048576.0;
      }
      return 0.0;
  }
  static inline void qmxy_pin_thread_core(int logical_core) {
      if (logical_core >= 0 && logical_core < 64) {
          SetThreadAffinityMask(GetCurrentThread(), ((DWORD_PTR)1u) << logical_core);
      }
  }
  static inline void qmxy_close_fd(qmxy_fd_t fd) {
      if (qmxy_fd_valid(fd)) CloseHandle(fd);
  }
  static inline int64_t qmxy_pread_once(qmxy_fd_t fd, uint8_t *dst, size_t n, qmxy_off_t off) {
      OVERLAPPED ov;
      memset(&ov, 0, sizeof(ov));
      ov.Offset = (DWORD)((uint64_t)off & 0xFFFFFFFFu);
      ov.OffsetHigh = (DWORD)((uint64_t)off >> 32);
      ov.hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
      if (!ov.hEvent) return -1;
      DWORD got = 0;
      BOOL ok = ReadFile(fd, dst, (DWORD)n, &got, &ov);
      if (!ok) {
          DWORD err = GetLastError();
          if (err == ERROR_IO_PENDING) {
              ok = GetOverlappedResult(fd, &ov, &got, TRUE);
          } else if (err == ERROR_HANDLE_EOF) {
              CloseHandle(ov.hEvent);
              return 0;
          } else {
              CloseHandle(ov.hEvent);
              return -1;
          }
      }
      CloseHandle(ov.hEvent);
      return ok ? (int64_t)got : -1;
  }
  static inline int64_t qmxy_file_size(qmxy_fd_t fd) {
      LARGE_INTEGER li;
      if (!GetFileSizeEx(fd, &li)) return -1;
      return (int64_t)li.QuadPart;
  }
  static inline uint8_t *qmxy_mmap_ro_file(const char *path, size_t *out_sz, int willneed) {
      (void)willneed;
      HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
      if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed: %s (err=%lu)\n", path, GetLastError()); return NULL; }
      LARGE_INTEGER li;
      if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) { CloseHandle(h); return NULL; }
      *out_sz = (size_t)li.QuadPart;
      HANDLE fm = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
      CloseHandle(h);
      if (!fm) { fprintf(stderr, "CreateFileMapping failed: %s (err=%lu)\n", path, GetLastError()); return NULL; }
      void *view = MapViewOfFile(fm, FILE_MAP_READ, 0, 0, 0);
      CloseHandle(fm); // View retains its own kernel reference.
      if (!view) { fprintf(stderr, "MapViewOfFile failed: %s (err=%lu)\n", path, GetLastError()); return NULL; }
      return (uint8_t *)view;
  }
  static inline void qmxy_munmap_ro(void *ptr, size_t sz) {
      (void)sz;
      if (ptr) UnmapViewOfFile(ptr);
  }
  static inline void *qmxy_aligned_alloc(size_t align, size_t sz) {
      return _aligned_malloc(sz, align);
  }
  static inline void qmxy_aligned_free(void *ptr) {
      if (ptr) _aligned_free(ptr);
  }
  static inline double qmxy_now_s(void) {
      static LARGE_INTEGER freq = {0};
      if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
      LARGE_INTEGER c;
      QueryPerformanceCounter(&c);
      return (double)c.QuadPart / (double)freq.QuadPart;
  }
  static inline double qmxy_maxrss_mib(void) {
      PROCESS_MEMORY_COUNTERS pmc;
      if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
          return (double)pmc.PeakWorkingSetSize / 1048576.0;
      return 0.0;
  }
  static inline int qmxy_nproc(void) {
      SYSTEM_INFO si;
      GetSystemInfo(&si);
      return (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 2;
  }
  static inline int qmxy_access_ro(const char *path) {
      return _access(path, 4);
  }

  // Native Win32 threading (zero external pthread dependency on MSVC or MinGW!)
  typedef struct { HANDLE h; void *(*fn)(void *); void *arg; } qmxy_thread_t;
  typedef CRITICAL_SECTION qmxy_mutex_t;
  typedef CONDITION_VARIABLE qmxy_cond_t;
  #define QMXY_MUTEX_INITIALIZER {0}
  static inline DWORD WINAPI qmxy_win_tramp(LPVOID p) {
      qmxy_thread_t *t = (qmxy_thread_t *)p;
      t->fn(t->arg);
      return 0;
  }
  static inline int qmxy_thread_create(qmxy_thread_t *t, void *(*fn)(void *), void *arg) {
      t->fn = fn; t->arg = arg;
      t->h = CreateThread(NULL, 0, qmxy_win_tramp, t, 0, NULL);
      return t->h ? 0 : -1;
  }
  static inline void qmxy_thread_detach(qmxy_thread_t *t) {
      if (t->h) { CloseHandle(t->h); t->h = NULL; }
  }
  static inline void qmxy_thread_join(qmxy_thread_t *t) {
      if (t->h) { WaitForSingleObject(t->h, INFINITE); CloseHandle(t->h); t->h = NULL; }
  }
  static inline void qmxy_mutex_init_safe(qmxy_mutex_t *m) { InitializeCriticalSection(m); }
  static inline void qmxy_mutex_destroy_safe(qmxy_mutex_t *m) { DeleteCriticalSection(m); }
  static inline void qmxy_mutex_lock(qmxy_mutex_t *m) { EnterCriticalSection(m); }
  static inline void qmxy_mutex_unlock(qmxy_mutex_t *m) { LeaveCriticalSection(m); }
  static inline void qmxy_cond_init_safe(qmxy_cond_t *c) { InitializeConditionVariable(c); }
  static inline void qmxy_cond_destroy_safe(qmxy_cond_t *c) { (void)c; }
  static inline void qmxy_cond_wait(qmxy_cond_t *c, qmxy_mutex_t *m) { SleepConditionVariableCS(c, m, INFINITE); }
  static inline void qmxy_cond_broadcast(qmxy_cond_t *c) { WakeAllConditionVariable(c); }
  #define QMXY_ALIGN(n) __declspec(align(n))

#else
  #include <errno.h>
  #include <fcntl.h>
  #include <pthread.h>
  #include <sys/mman.h>
  #include <sys/resource.h>
  #include <sys/stat.h>
  #include <time.h>
  #include <unistd.h>
  #ifdef __APPLE__
    #include <mach/mach.h>
  #elif defined(__linux__)
    #include <sched.h>
  #endif
  #define qmxy_strdup strdup

  typedef int qmxy_fd_t;
  #define QMXY_INVALID_FD (-1)
  static inline int qmxy_fd_valid(qmxy_fd_t fd) { return fd >= 0; }
  typedef off_t qmxy_off_t;

  static inline qmxy_fd_t qmxy_open_ro(const char *path, int nocache) {
      int fd = open(path, O_RDONLY);
      if (fd >= 0 && nocache) {
  #ifdef F_NOCACHE
          fcntl(fd, F_NOCACHE, 1);
  #endif
  #ifdef F_RDAHEAD
          fcntl(fd, F_RDAHEAD, 0);
  #endif
      } else if (fd >= 0) {
  #ifdef F_RDAHEAD
          fcntl(fd, F_RDAHEAD, 1);
  #endif
      }
      return fd;
  }
  static inline void qmxy_close_fd(qmxy_fd_t fd) {
      if (fd >= 0) close(fd);
  }
  static inline int64_t qmxy_pread_once(qmxy_fd_t fd, uint8_t *dst, size_t n, qmxy_off_t off) {
      ssize_t r;
      do {
          r = pread(fd, dst, n, off);
      } while (r < 0 && errno == EINTR);
      return (int64_t)r;
  }
  static inline int64_t qmxy_file_size(qmxy_fd_t fd) {
      struct stat st;
      if (fstat(fd, &st) != 0) return -1;
      return (int64_t)st.st_size;
  }
  static inline uint8_t *qmxy_mmap_ro_file(const char *path, size_t *out_sz, int willneed) {
      int fd = open(path, O_RDONLY);
      if (fd < 0) { perror(path); return NULL; }
      struct stat st;
      if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
      *out_sz = (size_t)st.st_size;
      void *m = mmap(NULL, *out_sz, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      if (m == MAP_FAILED) { perror("mmap"); return NULL; }
  #ifdef MADV_WILLNEED
      if (willneed) madvise(m, *out_sz, MADV_WILLNEED);
  #else
      (void)willneed;
  #endif
      return (uint8_t *)m;
  }
  static inline void qmxy_munmap_ro(void *ptr, size_t sz) {
      if (ptr) munmap(ptr, sz);
  }
  static inline void *qmxy_aligned_alloc(size_t align, size_t sz) {
      void *p = NULL;
      if (posix_memalign(&p, align, sz) != 0) return NULL;
      return p;
  }
  static inline void qmxy_aligned_free(void *ptr) { free(ptr); }
  static inline double qmxy_now_s(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
  }
  static inline double qmxy_maxrss_mib(void) {
      struct rusage ru;
      if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  #ifdef __APPLE__
      return (double)ru.ru_maxrss / 1048576.0;
  #else
      return (double)ru.ru_maxrss / 1024.0;
  #endif
  }
  static inline int qmxy_nproc(void) {
      long n = sysconf(_SC_NPROCESSORS_ONLN);
      return (n > 0) ? (int)n : 2;
  }
  static inline int qmxy_access_ro(const char *path) { return access(path, R_OK); }
  static inline qmxy_fd_t qmxy_open_ro_direct(const char *path, int nocache) {
      return qmxy_open_ro(path, nocache);
  }
  static inline double qmxy_avail_ram_mib(void) {
  #ifdef __APPLE__
      vm_size_t page_sz = 0;
      mach_port_t host = mach_host_self();
      if (host_page_size(host, &page_sz) != KERN_SUCCESS) return 0.0;
      vm_statistics64_data_t vm;
      mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
      if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) return 0.0;
      uint64_t avail = ((uint64_t)vm.free_count + (uint64_t)vm.inactive_count + (uint64_t)vm.speculative_count) * (uint64_t)page_sz;
      return (double)avail / 1048576.0;
  #elif defined(__linux__)
      FILE *f = fopen("/proc/meminfo", "r");
      if (!f) return 0.0;
      char line[256];
      unsigned long long kb = 0;
      while (fgets(line, sizeof(line), f)) {
          if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
      }
      fclose(f);
      return (double)kb / 1024.0;
  #else
      return 0.0;
  #endif
  }
  static inline void qmxy_pin_thread_core(int logical_core) {
  #if defined(__linux__) && !defined(__ANDROID__) && defined(CPU_SETSIZE)
      if (logical_core >= 0 && logical_core < CPU_SETSIZE) {
          cpu_set_t set;
          CPU_ZERO(&set);
          CPU_SET(logical_core, &set);
          sched_setaffinity(0, sizeof(set), &set);
      }
  #else
      (void)logical_core;
  #endif
  }

  typedef pthread_t qmxy_thread_t;
  typedef pthread_mutex_t qmxy_mutex_t;
  typedef pthread_cond_t qmxy_cond_t;
  #define QMXY_MUTEX_INITIALIZER PTHREAD_MUTEX_INITIALIZER
  static inline int qmxy_thread_create(qmxy_thread_t *t, void *(*fn)(void *), void *arg) {
      return pthread_create(t, NULL, fn, arg);
  }
  static inline void qmxy_thread_detach(qmxy_thread_t *t) { pthread_detach(*t); }
  static inline void qmxy_thread_join(qmxy_thread_t *t) { pthread_join(*t, NULL); }
  static inline void qmxy_mutex_init_safe(qmxy_mutex_t *m) { pthread_mutex_init(m, NULL); }
  static inline void qmxy_mutex_destroy_safe(qmxy_mutex_t *m) { pthread_mutex_destroy(m); }
  static inline void qmxy_mutex_lock(qmxy_mutex_t *m) { pthread_mutex_lock(m); }
  static inline void qmxy_mutex_unlock(qmxy_mutex_t *m) { pthread_mutex_unlock(m); }
  static inline void qmxy_cond_init_safe(qmxy_cond_t *c) { pthread_cond_init(c, NULL); }
  static inline void qmxy_cond_destroy_safe(qmxy_cond_t *c) { pthread_cond_destroy(c); }
  static inline void qmxy_cond_wait(qmxy_cond_t *c, qmxy_mutex_t *m) { pthread_cond_wait(c, m); }
  static inline void qmxy_cond_broadcast(qmxy_cond_t *c) { pthread_cond_broadcast(c); }
  #define QMXY_ALIGN(n) __attribute__((aligned(n)))
#endif

#endif
