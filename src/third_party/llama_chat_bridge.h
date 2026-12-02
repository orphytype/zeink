#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llama_chat_tmpl llama_chat_tmpl;
typedef struct llama_chat_render_result llama_chat_render_result;
typedef struct llama_chat_stream llama_chat_stream;

typedef struct llama_chat_diff_view {
    const char * reasoning_delta;
    size_t       reasoning_delta_len;
    const char * content_delta;
    size_t       content_delta_len;
    int32_t      tool_call_index; // -1 if no tool call delta
    const char * tool_call_id;
    size_t       tool_call_id_len;
    const char * tool_call_name;
    size_t       tool_call_name_len;
    const char * tool_call_args;
    size_t       tool_call_args_len;
} llama_chat_diff_view;

typedef struct llama_chat_tool_view {
    const char * id;
    size_t       id_len;
    const char * name;
    size_t       name_len;
    const char * arguments;
    size_t       arguments_len;
} llama_chat_tool_view;

// Compile verbatim tokenizer.chat_template from GGUF/.zeink metadata.
llama_chat_tmpl * llama_chat_tmpl_create(const char * src, size_t src_len, char * err_buf, size_t err_cap);
void llama_chat_tmpl_add_special(llama_chat_tmpl * tmpl, int32_t token_id, const char * text, size_t text_len);
void llama_chat_tmpl_destroy(llama_chat_tmpl * tmpl);

// Render an incoming raw OpenAI HTTP request JSON using official llama.cpp b12855 Jinja.
llama_chat_render_result * llama_chat_render(
    const llama_chat_tmpl * tmpl,
    const char *            req_json,
    size_t                  req_len,
    int                     allow_raw_prompt,
    char *                  err_buf,
    size_t                  err_cap);

const char * llama_chat_render_prompt(const llama_chat_render_result * res, size_t * out_len);
const char * llama_chat_render_gen_prefix(const llama_chat_render_result * res, size_t * out_len);
int          llama_chat_render_is_raw(const llama_chat_render_result * res);
int          llama_chat_render_tools_declared(const llama_chat_render_result * res);
int          llama_chat_render_thinking_enabled(const llama_chat_render_result * res);
const char * llama_chat_render_reasoning_effort(const llama_chat_render_result * res, size_t * out_len);
const char * llama_chat_render_forced_tool(const llama_chat_render_result * res, size_t * out_len);
size_t       llama_chat_render_image_count(const llama_chat_render_result * res);
const char * llama_chat_render_image_url(const llama_chat_render_result * res, size_t idx, size_t * out_len);
void         llama_chat_render_destroy(llama_chat_render_result * res);

// Official llama.cpp b12855 Inkling PEG output parser + common_chat_msg_diff SSE delta engine.
llama_chat_stream * llama_chat_stream_create(
    const llama_chat_tmpl * tmpl,
    const char *            req_json,
    size_t                  req_len,
    const char *            completion_id,
    size_t                  completion_id_len,
    const char *            initial_prefix,
    size_t                  initial_prefix_len,
    char *                  err_buf,
    size_t                  err_cap);

// Feed a generated token/piece into the parser and compute OpenAI streaming diffs.
// Returns 0 on success, non-zero on error.
int llama_chat_stream_feed(
    llama_chat_stream * st,
    int32_t             token_id,
    int                 is_special,
    const char *        piece,
    size_t              piece_len,
    int                 is_final,
    char *              err_buf,
    size_t              err_cap);

size_t llama_chat_stream_diff_count(const llama_chat_stream * st);
void   llama_chat_stream_diff_get(const llama_chat_stream * st, size_t idx, llama_chat_diff_view * out);

const char * llama_chat_stream_final_content(const llama_chat_stream * st, size_t * out_len);
const char * llama_chat_stream_final_reasoning(const llama_chat_stream * st, size_t * out_len);
size_t       llama_chat_stream_final_tool_count(const llama_chat_stream * st);
void         llama_chat_stream_final_tool_get(const llama_chat_stream * st, size_t idx, llama_chat_tool_view * out);

void llama_chat_stream_destroy(llama_chat_stream * st);

#ifdef __cplusplus
}
#endif
