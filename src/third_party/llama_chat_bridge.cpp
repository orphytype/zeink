#include "llama_chat_bridge.h"

#include "chat-peg-parser.h"
#include "chat.h"
#include "common.h"
#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "json.h"
#include "peg-parser.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;

static void write_err(char * err_buf, size_t err_cap, const std::string & msg) {
    if (!err_buf || err_cap == 0) return;
    size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

// Required by vendored chat-peg-parser.cpp (verbatim from llama.cpp b12855 common/chat.cpp).
common_json common_chat_tool_parameters(const common_json & function) {
    if (function.contains("parameters")) {
        const auto & params = function.at("parameters");
        if (!params.is_null() && !(params.is_object() && params.empty())) {
            return params;
        }
    }
    return common_json{{"type", "object"}, {"properties", common_json::object()}};
}

void common_chat_foreach_tool(const common_json & tools, const common_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const common_json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (tool.contains("function") && tool.at("function").contains("name") &&
            tool_choice.allows(tool.at("function").at("name").get<std::string>())) {
            fn(i, tool);
        }
    }
}

static std::string string_diff(const std::string & last, const std::string & current) {
    if (last.empty()) {
        return current;
    }
    if (!string_starts_with(current, last)) {
        if (string_starts_with(last, current)) {
            return "";
        }
        throw std::runtime_error("Invalid diff: '" + last + "' not found at start of '" + current + "'");
    }
    return current.substr(last.size());
}

// Verbatim from llama.cpp b12855 common/chat.cpp
std::vector<common_chat_msg_diff> common_chat_msg_diff::compute_diffs(const common_chat_msg & msg_prv,
                                                                      const common_chat_msg & msg_new) {
    std::vector<common_chat_msg_diff> diffs;
    if (msg_new.tool_calls.size() > msg_prv.tool_calls.size()) {
        diffs.reserve(msg_new.tool_calls.size() - msg_prv.tool_calls.size() + 3);
    } else {
        diffs.reserve(3);
    }

    if (msg_prv.reasoning_content != msg_new.reasoning_content) {
        auto & diff = diffs.emplace_back();
        diff.reasoning_content_delta = string_diff(msg_prv.reasoning_content, msg_new.reasoning_content);
    }
    if (msg_prv.content != msg_new.content) {
        auto & diff = diffs.emplace_back();
        diff.content_delta = string_diff(msg_prv.content, msg_new.content);
    }

    if (msg_new.tool_calls.size() < msg_prv.tool_calls.size()) {
        throw std::runtime_error("Invalid diff: now finding less tool calls!");
    }

    if (!msg_prv.tool_calls.empty()) {
        const auto idx = msg_prv.tool_calls.size() - 1;
        const auto & pref = msg_prv.tool_calls[idx];
        const auto & newf = msg_new.tool_calls[idx];
        if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty()) {
            bool is_prefix = (newf.name.rfind(pref.name, 0) == 0);
            if (!is_prefix) {
                throw std::runtime_error("Invalid diff: tool call mismatch!");
            }
        }
        const auto args_diff = string_diff(pref.arguments, newf.arguments);
        if (!args_diff.empty() || pref.id != newf.id || pref.name != newf.name) {
            auto & diff = diffs.emplace_back();
            diff.tool_call_index = idx;
            if (pref.id != newf.id || pref.name != newf.name) {
                diff.tool_call_delta.id = newf.id;
                diff.tool_call_delta.name = newf.name;
            }
            diff.tool_call_delta.arguments = args_diff;
        }
    }
    for (size_t idx = msg_prv.tool_calls.size(); idx < msg_new.tool_calls.size(); ++idx) {
        auto & diff = diffs.emplace_back();
        diff.tool_call_index = idx;
        diff.tool_call_delta = msg_new.tool_calls[idx];
    }

    return diffs;
}

struct llama_chat_tmpl {
    std::string       src;
    jinja::program    prog;
    jinja::caps       caps;
    common_peg_tokens specials;
};

struct llama_chat_render_result {
    std::string              prompt;
    std::string              gen_prefix;
    std::string              forced_tool;
    std::string              reasoning_effort;
    std::vector<std::string> images;
    bool                     is_raw = false;
    bool                     tools_declared = false;
    bool                     thinking_enabled = true;
};

struct llama_chat_stream {
    common_peg_arena                  parser;
    common_peg_tokens                 specials;
    std::string                       completion_id;
    std::string                       text;
    std::vector<llama_token>          tokens;
    common_chat_msg                   prev_msg;
    common_chat_msg                   cur_msg;
    std::vector<std::string>          tool_call_ids;
    std::vector<common_chat_msg_diff> last_diffs;
    bool                              extract_reasoning = true;
    bool                              has_tools = false;
    bool                              parallel_tool_calls = true;
};

// Recursively normalize OpenAI content part(s) into Inkling template parts while
// extracting image URLs in exact traversal order.
static void normalize_content_parts(const json & val, const std::string & role, json & out_parts,
                                    std::vector<std::string> & images) {
    if (val.is_string()) {
        out_parts.push_back(json{{"type", "text"}, {"text", val.get<std::string>()}});
        return;
    }
    if (val.is_array()) {
        for (const auto & elem : val) {
            normalize_content_parts(elem, role, out_parts, images);
        }
        return;
    }
    if (!val.is_object()) {
        return;
    }
    const std::string ptype = val.contains("type") && val.at("type").is_string() ? val.at("type").get<std::string>() : "";
    if (ptype.empty() || ptype == "text" || ptype == "input_text" || ptype == "output_text") {
        std::string txt;
        if (val.contains("text")) {
            const auto & tv = val.at("text");
            if (tv.is_string()) {
                txt = tv.get<std::string>();
            } else if (tv.is_object()) {
                if (tv.contains("value") && tv.at("value").is_string()) {
                    txt = tv.at("value").get<std::string>();
                } else if (tv.contains("text") && tv.at("text").is_string()) {
                    txt = tv.at("text").get<std::string>();
                }
            }
        } else if (val.contains("value") && val.at("value").is_string()) {
            txt = val.at("value").get<std::string>();
        } else if (val.contains("content") && val.at("content").is_string()) {
            txt = val.at("content").get<std::string>();
        }
        out_parts.push_back(json{{"type", "text"}, {"text", txt}});
        return;
    }
    if (ptype == "image" || ptype == "image_url" || ptype == "input_image") {
        if (role != "user" && role != "tool") {
            throw std::invalid_argument("Image content is only supported for user and tool messages");
        }
        std::string url;
        if (val.contains("image_url")) {
            const auto & iv = val.at("image_url");
            if (iv.is_string()) {
                url = iv.get<std::string>();
            } else if (iv.is_object() && iv.contains("url") && iv.at("url").is_string()) {
                url = iv.at("url").get<std::string>();
            }
        } else if (val.contains("url") && val.at("url").is_string()) {
            url = val.at("url").get<std::string>();
        }
        if (url.empty()) {
            throw std::invalid_argument("Missing image_url");
        }
        images.push_back(url);
        out_parts.push_back(json{{"type", "image_url"}});
        return;
    }
    if (ptype == "audio" || ptype == "input_audio" || ptype == "audio_url") {
        // Let the template raise or reject directly.
        out_parts.push_back(json{{"type", ptype}});
        return;
    }
    // Unwrap nested harness containers (e.g. tool_result/message wrappers) without silently dropping text.
    for (const char * k : {"content", "parts", "output", "result"}) {
        if (val.contains(k) && (val.at(k).is_string() || val.at(k).is_array() || val.at(k).is_object())) {
            normalize_content_parts(val.at(k), role, out_parts, images);
            return;
        }
    }
    if (val.contains("value") && val.at("value").is_string()) {
        out_parts.push_back(json{{"type", "text"}, {"text", val.at("value").get<std::string>()}});
        return;
    }
    // Pass through unknown type so the Jinja template raises the exact error.
    out_parts.push_back(val);
}

static bool resolve_reasoning_effort(const json & req, json & out_eff, std::string & out_label) {
    const json * raw = nullptr;
    if (req.contains("reasoning_effort") && !req.at("reasoning_effort").is_null()) {
        raw = &req.at("reasoning_effort");
    } else if (req.contains("reasoning") && req.at("reasoning").is_object() &&
               req.at("reasoning").contains("effort") && !req.at("reasoning").at("effort").is_null()) {
        raw = &req.at("reasoning").at("effort");
    } else if (req.contains("chat_template_kwargs") && req.at("chat_template_kwargs").is_object() &&
               req.at("chat_template_kwargs").contains("reasoning_effort") &&
               !req.at("chat_template_kwargs").at("reasoning_effort").is_null()) {
        raw = &req.at("chat_template_kwargs").at("reasoning_effort");
    } else if (req.contains("enable_thinking") && req.at("enable_thinking").is_boolean()) {
        const bool en = req.at("enable_thinking").get<bool>();
        out_eff = en ? json("high") : json("none");
        out_label = en ? "high(enable_thinking)" : "none(enable_thinking)";
        return en;
    }

    if (!raw) {
        out_eff = json("high");
        out_label = "high(default)";
        return true;
    }

    if (raw->is_boolean()) {
        const bool en = raw->get<bool>();
        out_eff = en ? json("high") : json("none");
        out_label = en ? "high" : "none";
        return en;
    }
    if (raw->is_number()) {
        double v = raw->get<double>();
        if (v > 0.99 && v <= 1.0) v = 0.99;
        out_eff = json(v);
        out_label = out_eff.dump();
        return v > 0.0;
    }
    if (raw->is_string()) {
        std::string s = string_strip(raw->get<std::string>());
        std::string low = s;
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low == "off" || low == "disabled" || low == "false") {
            out_eff = json("none");
            out_label = "none";
            return false;
        }
        if (low == "default" || low == "auto" || low == "true") {
            out_eff = json("high");
            out_label = "high";
            return true;
        }
        // Accept numeric strings like "0", "0.5", "0.9".
        try {
            size_t parsed = 0;
            double v = std::stod(low, &parsed);
            if (parsed == low.size()) {
                if (v > 0.99 && v <= 1.0) v = 0.99;
                out_eff = json(v);
                out_label = low;
                return v > 0.0;
            }
        } catch (...) {}
        out_eff = json(low);
        out_label = low;
        return low != "none";
    }
    out_eff = *raw;
    out_label = raw->dump();
    return true;
}

static void parse_tools_and_choice(const json & req, json & out_tools, common_chat_tool_choice & choice,
                                   std::string & forced_tool, bool & has_tools) {
    choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
    forced_tool.clear();
    has_tools = false;
    out_tools = json();

    std::string named_choice;
    if (req.contains("tool_choice") && !req.at("tool_choice").is_null()) {
        const auto & tc = req.at("tool_choice");
        if (tc.is_string()) {
            const std::string s = tc.get<std::string>();
            if (s == "none") {
                choice = COMMON_CHAT_TOOL_CHOICE_NONE;
            } else if (s == "required") {
                choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
            } else if (s == "auto") {
                choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
            } else {
                throw std::invalid_argument("Invalid tool_choice: " + s);
            }
        } else if (tc.is_object()) {
            if (tc.contains("function") && tc.at("function").is_object() &&
                tc.at("function").contains("name") && tc.at("function").at("name").is_string()) {
                named_choice = tc.at("function").at("name").get<std::string>();
                choice.mode = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
                choice.allowed.push_back(named_choice);
            } else {
                throw std::invalid_argument("Invalid tool_choice object");
            }
        }
    }

    if (!req.contains("tools") || req.at("tools").is_null() || choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
        if (!named_choice.empty() || choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            throw std::invalid_argument("tool_choice requires declared tools");
        }
        return;
    }
    if (!req.at("tools").is_array()) {
        throw std::invalid_argument("Expected 'tools' to be an array");
    }

    json filtered = json::array();
    std::string first_name;
    for (const auto & item : req.at("tools")) {
        if (!item.is_object()) continue;
        const json & fn = item.contains("function") && item.at("function").is_object() ? item.at("function") : item;
        if (!fn.contains("name") || !fn.at("name").is_string()) {
            throw std::invalid_argument("Invalid tool declaration: missing function.name");
        }
        const std::string name = fn.at("name").get<std::string>();
        if (!named_choice.empty() && name != named_choice) {
            continue;
        }
        if (first_name.empty()) first_name = name;
        filtered.push_back(item);
    }

    if (!named_choice.empty()) {
        if (filtered.empty()) {
            throw std::invalid_argument("Unknown tool in tool_choice: " + named_choice);
        }
        forced_tool = named_choice;
    } else if (choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
        if (filtered.empty()) {
            throw std::invalid_argument("tool_choice='required' with no tools");
        }
        if (filtered.size() == 1) {
            forced_tool = first_name;
        }
    }

    if (!filtered.empty()) {
        has_tools = true;
        out_tools = std::move(filtered);
    }
}

// Build Inkling-2-Mini PEG parser matching official llama.cpp b12855 common/parsers/inkling.cpp.
static common_peg_arena build_inkling_peg_parser(const common_peg_tokens & specials, const json & tools,
                                                 const common_chat_tool_choice & tool_choice,
                                                 bool parallel_tool_calls, bool extract_reasoning) {
    const std::string HEADER    = "<|message_model|>";
    const std::string THINK     = "<|content_thinking|>";
    const std::string TEXT      = "<|content_text|>";
    const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    const std::string END       = "<|end_message|>";

    const bool has_tools = tools.is_array() && !tools.empty();
    const bool use_tools = has_tools && tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    return build_chat_peg_parser(specials, [&](common_chat_peg_builder & p) {
        auto header = p.token(HEADER);
        auto end    = p.token(END);

        auto think    = p.token(THINK);
        auto thinking = p.rule("thinking", extract_reasoning
                                               ? think + p.reasoning(p.until(end)) + end
                                               : p.atomic(p.content(think)) + p.content(p.until(end) + end));
        auto text     = p.rule("text", p.token(TEXT) + p.content(p.until(end)) + end);

        auto blocks = p.zero_or_more(header + (thinking | text));

        if (!use_tools) {
            return blocks;
        }

        auto tool_json = p.token(TOOL_JSON);
        auto tool_body = [&](const common_peg_parser & json_name) {
            return p.tool_open(p.literal("{"))
                   << p.json_member("name", p.literal("\"") + p.tool_name(json_name) + p.literal("\""))
                   << p.literal(",")
                   << p.json_member("args", p.tool_args(p.json()))
                   << p.tool_close(p.literal("}")) + end;
        };

        if (tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            auto tc_choice = p.choice();
            common_chat_foreach_tool(tools, tool_choice, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                std::string  quoted   = json(name).dump();
                auto         json_name = p.literal(quoted.substr(1, quoted.size() - 2));
                tc_choice |= p.rule("tool-" + std::to_string(tool_index),
                                    p.tool(p.optional(p.literal(name)) + tool_json + tool_body(json_name)));
            });
            auto calls = parallel_tool_calls ? tc_choice + p.zero_or_more(header + tc_choice) : tc_choice;
            return blocks + header + calls;
        }

        auto name  = p.until(tool_json);
        auto body  = tool_body(p.string_content('"'));
        auto next  = p.rule("tool-call", header + p.tool(name + tool_json + body));
        auto more  = parallel_tool_calls ? p.zero_or_more(next) : p.eps();
        auto calls = header + name + p.trigger_rule("tool-calls", tool_json, body + more);

        return blocks + p.optional(calls);
    });
}

// Tokenize any embedded special tokens inside a fixed string prefix (used to seed initial_prefix).
static void append_text_with_specials(const common_peg_tokens & specials, const std::string & s,
                                      std::string & out_text, std::vector<llama_token> & out_tokens) {
    size_t pos = 0;
    while (pos < s.size()) {
        llama_token matched_id = LLAMA_TOKEN_NULL;
        size_t matched_len = 0;
        if (s[pos] == '<') {
            for (const auto & [tok_text, tid] : specials.ids) {
                if (tok_text.size() > matched_len && pos + tok_text.size() <= s.size() &&
                    s.compare(pos, tok_text.size(), tok_text) == 0) {
                    matched_id = tid;
                    matched_len = tok_text.size();
                }
            }
        }
        if (matched_id != LLAMA_TOKEN_NULL) {
            out_text.append(s, pos, matched_len);
            out_tokens.push_back(matched_id);
            for (size_t k = 1; k < matched_len; ++k) out_tokens.push_back(LLAMA_TOKEN_NULL);
            pos += matched_len;
        } else {
            out_text.push_back(s[pos]);
            out_tokens.push_back(0); // non-null sentinel so preceding token_parser stops here
            pos += 1;
        }
    }
}

static common_chat_msg parse_inkling_input(const common_peg_arena & parser, const std::string & text,
                                           const std::vector<llama_token> & tokens, bool is_partial) {
    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
    if (!is_partial) {
        flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
    }
    common_peg_parse_context ctx(text, tokens, flags);
    auto result = parser.parse(ctx);
    if (result.fail()) {
        if (!is_partial) {
            // Fall back to partial parse on truncated output (e.g. max_tokens cut mid-block).
            return parse_inkling_input(parser, text, tokens, true);
        }
        common_chat_msg msg;
        msg.role = "assistant";
        if (result.end > 0) {
            common_chat_peg_mapper mapper(msg);
            mapper.from_ast(ctx.ast, result);
        }
        return msg;
    }
    common_chat_msg msg;
    msg.role = "assistant";
    common_chat_peg_mapper mapper(msg);
    mapper.from_ast(ctx.ast, result);
    return msg;
}

extern "C" {

llama_chat_tmpl * llama_chat_tmpl_create(const char * src, size_t src_len, char * err_buf, size_t err_cap) {
    try {
        auto tmpl = std::make_unique<llama_chat_tmpl>();
        tmpl->src.assign(src, src_len);
        jinja::lexer lexer;
        auto lex_res = lexer.tokenize(tmpl->src);
        tmpl->prog = jinja::parse_from_tokens(lex_res);
        tmpl->caps = jinja::caps_get(tmpl->prog);
        return tmpl.release();
    } catch (const std::exception & e) {
        write_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

void llama_chat_tmpl_add_special(llama_chat_tmpl * tmpl, int32_t token_id, const char * text, size_t text_len) {
    if (!tmpl || !text || text_len == 0) return;
    std::string s(text, text_len);
    tmpl->specials.ids[s] = token_id;
    tmpl->specials.tokens.emplace(token_id, common_peg_token{std::move(s), LLAMA_TOKEN_ATTR_CONTROL});
}

void llama_chat_tmpl_destroy(llama_chat_tmpl * tmpl) {
    delete tmpl;
}

llama_chat_render_result * llama_chat_render(
    const llama_chat_tmpl * tmpl,
    const char *            req_json,
    size_t                  req_len,
    int                     allow_raw_prompt,
    char *                  err_buf,
    size_t                  err_cap) {
    try {
        if (!tmpl) {
            write_err(err_buf, err_cap, "Null chat template");
            return nullptr;
        }
        auto res = std::make_unique<llama_chat_render_result>();
        json req = json::parse(std::string(req_json, req_len));
        if (!req.is_object()) {
            throw std::invalid_argument("Expected JSON object request");
        }

        if (allow_raw_prompt && req.contains("prompt") && req.at("prompt").is_string()) {
            res->prompt = req.at("prompt").get<std::string>();
            res->is_raw = true;
            return res.release();
        }

        // Normalize tools & tool_choice
        json tools_val;
        common_chat_tool_choice choice;
        bool has_tools = false;
        parse_tools_and_choice(req, tools_val, choice, res->forced_tool, has_tools);
        res->tools_declared = has_tools;
        json resolved_eff;
        res->thinking_enabled = resolve_reasoning_effort(req, resolved_eff, res->reasoning_effort);

        // Normalize messages (OpenAI -> Jinja template input)
        json norm_msgs = json::array();
        if (req.contains("messages") && req.at("messages").is_array()) {
            for (const auto & m : req.at("messages")) {
                if (!m.is_object()) {
                    throw std::invalid_argument("Invalid message: expected object");
                }
                if (!m.contains("role") || !m.at("role").is_string()) {
                    throw std::invalid_argument("Invalid message: missing role");
                }
                json nm = m;
                std::string role = m.at("role").get<std::string>();
                if (role == "developer") {
                    role = "system";
                    nm["role"] = "system";
                }

                if (m.contains("content")) {
                    const auto & cv = m.at("content");
                    if (cv.is_array() || cv.is_object()) {
                        json parts = json::array();
                        normalize_content_parts(cv, role, parts, res->images);
                        nm["content"] = std::move(parts);
                    }
                }

                // Canonicalize tool_calls[].function.arguments from JSON string -> parsed JSON object
                // (required by Inkling's verbatim tokenizer.chat_template).
                if (role == "assistant" && m.contains("tool_calls") && m.at("tool_calls").is_array()) {
                    json tcs = json::array();
                    for (const auto & tc : m.at("tool_calls")) {
                        if (!tc.is_object() || !tc.contains("function") || !tc.at("function").is_object()) {
                            throw std::invalid_argument("Invalid tool_call object");
                        }
                        json ntc = tc;
                        auto & fn = ntc["function"];
                        if (fn.contains("arguments")) {
                            const auto & av = fn.at("arguments");
                            if (av.is_string()) {
                                const std::string s = av.get<std::string>();
                                if (s.empty()) {
                                    fn["arguments"] = json::object();
                                } else {
                                    fn["arguments"] = json::parse(s);
                                }
                            } else if (av.is_null()) {
                                fn["arguments"] = json::object();
                            }
                        } else {
                            fn["arguments"] = json::object();
                        }
                        tcs.push_back(std::move(ntc));
                    }
                    nm["tool_calls"] = std::move(tcs);
                }

                // Accept reasoning alias as reasoning_content if reasoning_content is absent.
                if (role == "assistant" && !nm.contains("reasoning_content") &&
                    m.contains("reasoning") && m.at("reasoning").is_string()) {
                    nm["reasoning_content"] = m.at("reasoning");
                }

                norm_msgs.push_back(std::move(nm));
            }
        }

        // Build Jinja context matching official llama.cpp b12855 common_chat_template_direct_apply_impl
        jinja::context ctx(tmpl->src);
        json inp = json{
            {"messages", std::move(norm_msgs)},
            {"bos_token", ""},
            {"eos_token", "<|content_model_end_sampling|>"},
            {"add_generation_prompt", true},
            {"enable_thinking", res->thinking_enabled},
        };
        if (has_tools) {
            inp["tools"] = std::move(tools_val);
        }
        inp["reasoning_effort"] = std::move(resolved_eff);

        jinja::global_from_json(ctx, inp, false);
        jinja::runtime runtime(ctx);
        const jinja::value results = runtime.execute(tmpl->prog);
        auto parts = jinja::runtime::gather_string_parts(results);
        res->prompt = parts->val_str.str();

        // Inkling 2 generates `<|message_model|>...` itself (generation_prompt is empty).
        // Only when the caller explicitly forces a single tool via tool_choice do we seed
        // the forced tool call prefix so greedy/sampled decode completes its JSON args.
        if (!res->forced_tool.empty()) {
            res->gen_prefix = "<|message_model|>" + res->forced_tool + "<|content_invoke_tool_json|>{\"name\":" +
                              json(res->forced_tool).dump() + ",\"args\":";
        }

        return res.release();
    } catch (const std::exception & e) {
        write_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

const char * llama_chat_render_prompt(const llama_chat_render_result * res, size_t * out_len) {
    if (!res) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = res->prompt.size();
    return res->prompt.c_str();
}

const char * llama_chat_render_gen_prefix(const llama_chat_render_result * res, size_t * out_len) {
    if (!res) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = res->gen_prefix.size();
    return res->gen_prefix.c_str();
}

int llama_chat_render_is_raw(const llama_chat_render_result * res) {
    return res && res->is_raw ? 1 : 0;
}

int llama_chat_render_tools_declared(const llama_chat_render_result * res) {
    return res && res->tools_declared ? 1 : 0;
}

int llama_chat_render_thinking_enabled(const llama_chat_render_result * res) {
    return res && res->thinking_enabled ? 1 : 0;
}

const char * llama_chat_render_reasoning_effort(const llama_chat_render_result * res, size_t * out_len) {
    if (!res || res->reasoning_effort.empty()) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = res->reasoning_effort.size();
    return res->reasoning_effort.c_str();
}

const char * llama_chat_render_forced_tool(const llama_chat_render_result * res, size_t * out_len) {
    if (!res || res->forced_tool.empty()) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = res->forced_tool.size();
    return res->forced_tool.c_str();
}

size_t llama_chat_render_image_count(const llama_chat_render_result * res) {
    return res ? res->images.size() : 0;
}

const char * llama_chat_render_image_url(const llama_chat_render_result * res, size_t idx, size_t * out_len) {
    if (!res || idx >= res->images.size()) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = res->images[idx].size();
    return res->images[idx].c_str();
}

void llama_chat_render_destroy(llama_chat_render_result * res) {
    delete res;
}

llama_chat_stream * llama_chat_stream_create(
    const llama_chat_tmpl * tmpl,
    const char *            req_json,
    size_t                  req_len,
    const char *            completion_id,
    size_t                  completion_id_len,
    const char *            initial_prefix,
    size_t                  initial_prefix_len,
    char *                  err_buf,
    size_t                  err_cap) {
    try {
        if (!tmpl) {
            write_err(err_buf, err_cap, "Null chat template");
            return nullptr;
        }
        auto st = std::make_unique<llama_chat_stream>();
        st->specials = tmpl->specials;
        st->completion_id.assign(completion_id ? completion_id : "", completion_id_len);
        st->prev_msg.role = "assistant";
        st->cur_msg.role = "assistant";

        json req = json::parse(std::string(req_json, req_len));
        json tools_val;
        common_chat_tool_choice choice;
        std::string forced_tool;
        parse_tools_and_choice(req, tools_val, choice, forced_tool, st->has_tools);

        st->parallel_tool_calls = true;
        if (req.contains("parallel_tool_calls") && req.at("parallel_tool_calls").is_boolean()) {
            st->parallel_tool_calls = req.at("parallel_tool_calls").get<bool>();
        }
        st->extract_reasoning = true;
        st->parser = build_inkling_peg_parser(st->specials, tools_val, choice, st->parallel_tool_calls, st->extract_reasoning);

        if (initial_prefix && initial_prefix_len > 0) {
            append_text_with_specials(st->specials, std::string(initial_prefix, initial_prefix_len), st->text, st->tokens);
        }

        return st.release();
    } catch (const std::exception & e) {
        write_err(err_buf, err_cap, e.what());
        return nullptr;
    }
}

int llama_chat_stream_feed(
    llama_chat_stream * st,
    int32_t             token_id,
    int                 is_special,
    const char *        piece,
    size_t              piece_len,
    int                 is_final,
    char *              err_buf,
    size_t              err_cap) {
    try {
        if (!st) {
            write_err(err_buf, err_cap, "Null chat stream");
            return -1;
        }
        st->last_diffs.clear();

        if (piece && piece_len > 0) {
            st->text.append(piece, piece_len);
            // llama.cpp b12855 token-aware PEG parser marks byte 0 of EVERY token piece
            // with its token ID (and LLAMA_TOKEN_NULL for continuation bytes 1..len-1),
            // so token_parser advances strictly to the end of the special token's bytes.
            const llama_token start_tid = (token_id >= 0) ? token_id : 0;
            st->tokens.push_back(start_tid);
            for (size_t k = 1; k < piece_len; ++k) {
                st->tokens.push_back(LLAMA_TOKEN_NULL);
            }
        }

        if (st->text.empty()) {
            return 0;
        }

        auto parsed = parse_inkling_input(st->parser, st->text, st->tokens, is_final == 0);
        // Assign stable OpenAI call_<id>_<idx> tool call IDs before diffing.
        std::string id_stem = st->completion_id;
        if (string_starts_with(id_stem, "chatcmpl-")) {
            id_stem = id_stem.substr(9);
        }
        parsed.set_tool_call_ids(st->tool_call_ids, [&]() {
            return "call_" + id_stem + "_" + std::to_string(st->tool_call_ids.size());
        });

        // Only advance cur_msg when parsed is monotonic w.r.t. prev_msg (protects against
        // transient partial-UTF8 or mid-token PEG states).
        if (!parsed.empty() || is_final) {
            if (is_final && parsed.empty() && !st->text.empty()) {
                std::fprintf(stderr, "[zeink] chat parser produced empty msg for raw output (%zu bytes): %.*s\n",
                             st->text.size(), (int)std::min<size_t>(st->text.size(), 256), st->text.c_str());
            }
            try {
                auto diffs = common_chat_msg_diff::compute_diffs(st->prev_msg, parsed);
                st->last_diffs = std::move(diffs);
                st->prev_msg = parsed;
                st->cur_msg = std::move(parsed);
            } catch (const std::exception &) {
                // Transient non-monotonic partial parse while mid-tag: wait for next token.
                if (is_final) {
                    st->cur_msg = std::move(parsed);
                }
            }
        }
        return 0;
    } catch (const std::exception & e) {
        write_err(err_buf, err_cap, e.what());
        return -1;
    }
}

size_t llama_chat_stream_diff_count(const llama_chat_stream * st) {
    return st ? st->last_diffs.size() : 0;
}

void llama_chat_stream_diff_get(const llama_chat_stream * st, size_t idx, llama_chat_diff_view * out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->tool_call_index = -1;
    if (!st || idx >= st->last_diffs.size()) return;
    const auto & d = st->last_diffs[idx];
    out->reasoning_delta     = d.reasoning_content_delta.c_str();
    out->reasoning_delta_len = d.reasoning_content_delta.size();
    out->content_delta       = d.content_delta.c_str();
    out->content_delta_len   = d.content_delta.size();
    if (d.tool_call_index != std::string::npos) {
        out->tool_call_index    = static_cast<int32_t>(d.tool_call_index);
        out->tool_call_id       = d.tool_call_delta.id.c_str();
        out->tool_call_id_len   = d.tool_call_delta.id.size();
        out->tool_call_name     = d.tool_call_delta.name.c_str();
        out->tool_call_name_len = d.tool_call_delta.name.size();
        out->tool_call_args     = d.tool_call_delta.arguments.c_str();
        out->tool_call_args_len = d.tool_call_delta.arguments.size();
    }
}

const char * llama_chat_stream_final_content(const llama_chat_stream * st, size_t * out_len) {
    if (!st) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = st->cur_msg.content.size();
    return st->cur_msg.content.c_str();
}

const char * llama_chat_stream_final_reasoning(const llama_chat_stream * st, size_t * out_len) {
    if (!st) { if (out_len) *out_len = 0; return ""; }
    if (out_len) *out_len = st->cur_msg.reasoning_content.size();
    return st->cur_msg.reasoning_content.c_str();
}

size_t llama_chat_stream_final_tool_count(const llama_chat_stream * st) {
    return st ? st->cur_msg.tool_calls.size() : 0;
}

void llama_chat_stream_final_tool_get(const llama_chat_stream * st, size_t idx, llama_chat_tool_view * out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!st || idx >= st->cur_msg.tool_calls.size()) return;
    const auto & tc = st->cur_msg.tool_calls[idx];
    out->id            = tc.id.c_str();
    out->id_len        = tc.id.size();
    out->name          = tc.name.c_str();
    out->name_len      = tc.name.size();
    out->arguments     = tc.arguments.c_str();
    out->arguments_len = tc.arguments.size();
}

void llama_chat_stream_destroy(llama_chat_stream * st) {
    delete st;
}

} // extern "C"
