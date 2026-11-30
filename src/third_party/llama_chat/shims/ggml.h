#pragma once
#include <cassert>
#include <cstdio>
#include <cstdlib>

#ifndef GGML_ASSERT
#define GGML_ASSERT(x) do { if (!(x)) { std::fprintf(stderr, "GGML_ASSERT failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); std::abort(); } } while (0)
#endif

#ifndef GGML_ABORT
#define GGML_ABORT(...) do { std::fprintf(stderr, "GGML_ABORT: " __VA_ARGS__); std::fprintf(stderr, "\n"); std::abort(); } while (0)
#endif
