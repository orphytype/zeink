#pragma once
#include "ggml.h"
#include <cstdint>

typedef int32_t llama_token;
static constexpr llama_token LLAMA_TOKEN_NULL = -1;

enum llama_token_attr {
    LLAMA_TOKEN_ATTR_UNDEFINED    = 0,
    LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0,
    LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1,
    LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2,
    LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3,
    LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4,
    LLAMA_TOKEN_ATTR_BYTE         = 1 << 5,
    LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6,
    LLAMA_TOKEN_ATTR_LSTRIP       = 1 << 7,
    LLAMA_TOKEN_ATTR_RSTRIP       = 1 << 8,
    LLAMA_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
};

struct llama_vocab;

inline int32_t llama_vocab_n_tokens(const llama_vocab *) { return 0; }
inline llama_token_attr llama_vocab_get_attr(const llama_vocab *, llama_token) { return LLAMA_TOKEN_ATTR_UNDEFINED; }
inline const char * llama_vocab_get_text(const llama_vocab *, llama_token) { return ""; }
