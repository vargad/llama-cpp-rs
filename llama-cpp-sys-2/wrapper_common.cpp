#include "wrapper_common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <stdint.h>
#include <vector>

#include "llama.cpp/common/common.h"
#include "llama.cpp/common/fit.h"
#include "llama.cpp/common/json.h"
#include "llama.cpp/common/json-schema-to-grammar.h"
#include "llama.cpp/common/speculative.h"
#include "llama.cpp/include/llama.h"
#include "llama.cpp/src/llama-ext.h"
#include "wrapper_utils.h"

extern "C" llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar) {
    if (!schema_json || !out_grammar) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_grammar = nullptr;
    try {
        const auto schema = common_json::parse(schema_json);
        const auto grammar = json_schema_to_grammar(schema, force_gbnf);
        *out_grammar = llama_rs_dup_string(grammar);
        return *out_grammar ? LLAMA_RS_STATUS_OK : LLAMA_RS_STATUS_ALLOCATION_FAILED;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" void llama_rs_string_free(char * ptr) {
    if (ptr) {
        std::free(ptr);
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root) {
    try {
        return llama_sampler_init_grammar(vocab, grammar_str, grammar_root);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        std::vector<std::string> trigger_patterns;
        trigger_patterns.reserve(num_trigger_words);
        for (size_t i = 0; i < num_trigger_words; ++i) {
            const char * word = trigger_words ? trigger_words[i] : nullptr;
            if (word && word[0] != '\0') {
                trigger_patterns.push_back(regex_escape(word));
            }
        }
        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & pattern : trigger_patterns) {
            trigger_patterns_c.push_back(pattern.c_str());
        }
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns_c.data(),
            trigger_patterns_c.size(),
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens) {
    try {
        return llama_sampler_init_grammar_lazy_patterns(
            vocab,
            grammar_str,
            grammar_root,
            trigger_patterns,
            num_trigger_patterns,
            trigger_tokens,
            num_trigger_tokens);
    } catch (...) {
        return nullptr;
    }
}

extern "C" llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token) {
    if (!sampler) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    try {
        llama_sampler_accept(sampler, token);
        return LLAMA_RS_STATUS_OK;
    } catch (const std::exception &) {
        return LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

// Thin pass-through to llama.cpp's common_fit_params (a C++ symbol in libcommon).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
extern "C" int llama_rs_fit_params(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    const void * extra,
    enum ggml_log_level log_level) {
    if (!path_model) {
        return COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    return static_cast<int>(common_fit_params(
        {path_model},
        mparams,
        cparams,
        tensor_split,
        tensor_buft_overrides,
        margins,
        n_ctx_min,
        static_cast<const common_fit_extra_model *>(extra),
        log_level));
}

namespace {

// Index of `dev` in ggml's device registry, or -1.
int32_t llama_rs_registry_index(ggml_backend_dev_t dev) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_get(i) == dev) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

// The devices of the tensor overrides' non-host buffers.
std::vector<ggml_backend_dev_t> llama_rs_override_devices(const llama_model_params * mparams) {
    std::vector<ggml_backend_dev_t> devs;
    for (const auto * entry = mparams->tensor_buft_overrides; entry && entry->pattern; ++entry) {
        if (entry->buft && !ggml_backend_buft_is_host(entry->buft)) {
            devs.push_back(ggml_backend_buft_get_device(entry->buft));
        }
    }
    return devs;
}

// The devices llama.cpp selects for the model. Device selection happens before any weights
// are read, so a vocabulary-only load suffices. Throws when the model cannot be loaded.
std::vector<ggml_backend_dev_t> llama_rs_select_devices(
    const char * path_model,
    const llama_model_params * mparams) {
    llama_model_params params = *mparams;
    params.vocab_only = true;
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.tensor_buft_overrides = nullptr;
    params.progress_callback = nullptr;
    params.progress_callback_user_data = nullptr;
    llama_model * model = llama_model_load_from_file(path_model, params);
    if (!model) {
        throw std::runtime_error("failed to load model");
    }
    std::vector<ggml_backend_dev_t> devs;
    for (int i = 0; i < llama_model_n_devices(model); ++i) {
        devs.push_back(llama_model_get_device(model, i));
    }
    llama_model_free(model);
    return devs;
}

// RAII: send llama logs below min_level to the debug level (as common/fit.cpp does).
struct llama_rs_log_scope {
    explicit llama_rs_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&callback, &user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * data) {
            const auto * self = static_cast<const llama_rs_log_scope *>(data);
            self->callback(level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, self->user_data);
        }, this);
    }
    ~llama_rs_log_scope() {
        llama_log_set(callback, user_data);
    }
    llama_rs_log_scope(const llama_rs_log_scope &) = delete;
    llama_rs_log_scope & operator=(const llama_rs_log_scope &) = delete;

    ggml_log_callback callback;
    void * user_data;
    ggml_log_level min_level;
};

} // namespace

extern "C" llama_rs_status llama_rs_get_device_memory_data(
    const char * path_model,
    const struct llama_model_params * mparams,
    const struct llama_context_params * cparams,
    struct llama_rs_device_memory_data * out,
    size_t out_capacity,
    size_t * out_count,
    enum ggml_log_level log_level) {
    if (!path_model || !mparams || !cparams || !out || !out_count) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_count = 0;
    ggml_log_callback original_log_callback;
    void * original_log_user_data;
    llama_log_get(&original_log_callback, &original_log_user_data);
    try {
        // Checked before the dry run: building its graph with weights on a device the model
        // does not use aborts the process (ggml-backend's "cannot run the operation").
        const auto override_devs = llama_rs_override_devices(mparams);
        if (!override_devs.empty()) {
            llama_rs_log_scope log_scope(log_level);
            const auto model_devs = llama_rs_select_devices(path_model, mparams);
            for (const auto dev : override_devs) {
                if (std::find(model_devs.begin(), model_devs.end(), dev) == model_devs.end()) {
                    return LLAMA_RS_STATUS_OVERRIDE_OUTSIDE_MODEL_DEVICES;
                }
            }
        }

        std::vector<ggml_backend_dev_t> devs;
        uint32_t hp_ngl = 0;
        uint32_t hp_ngl_skip = 0;
        uint32_t hp_n_ctx_train = 0;
        uint32_t hp_n_expert = 0;
        const auto data = common_get_device_memory_data(
            {path_model},
            mparams,
            cparams,
            devs,
            hp_ngl,
            hp_ngl_skip,
            hp_n_ctx_train,
            hp_n_expert,
            log_level);

        if (data.size() > out_capacity) {
            *out_count = data.size();
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }

        for (size_t i = 0; i < data.size(); ++i) {
            out[i] = {
                data[i].total,
                data[i].free,
                static_cast<uint64_t>(data[i].model),
                static_cast<uint64_t>(data[i].context),
                static_cast<uint64_t>(data[i].compute),
                // The last entry is the host; the others follow the model's devices.
                i < devs.size() ? llama_rs_registry_index(devs[i]) : -1,
            };
        }
        *out_count = data.size();
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        llama_log_set(original_log_callback, original_log_user_data);
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_model_devices(
    const char * path_model,
    const struct llama_model_params * mparams,
    int32_t * out,
    size_t out_capacity,
    size_t * out_count,
    enum ggml_log_level log_level) {
    if (!path_model || !mparams || !out || !out_count) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    *out_count = 0;
    try {
        llama_rs_log_scope log_scope(log_level);
        const auto devs = llama_rs_select_devices(path_model, mparams);
        if (devs.size() > out_capacity) {
            *out_count = devs.size();
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < devs.size(); ++i) {
            out[i] = llama_rs_registry_index(devs[i]);
        }
        *out_count = devs.size();
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" void llama_rs_memory_breakdown_print(const struct llama_context * ctx) {
    common_memory_breakdown_print(ctx);
}

struct llama_rs_mtp_speculative {
    common_params_speculative params;
    common_speculative * spec = nullptr;
    common_batch batch;
    std::vector<llama_token> prompt;
    std::vector<llama_token> draft;
    size_t last_draft_len = 0;
    bool draft_pending = false;
};

static constexpr llama_seq_id LLAMA_RS_MTP_SEQ_ID = 0;

static bool llama_rs_mtp_batch_compatible(const struct llama_batch & batch) {
    if (batch.n_tokens <= 0 || !batch.token || batch.embd || !batch.pos || !batch.n_seq_id ||
        !batch.seq_id) {
        return false;
    }
    for (int32_t k = 0; k < batch.n_tokens; ++k) {
        if (batch.n_seq_id[k] != 1 || !batch.seq_id[k] ||
            batch.seq_id[k][0] != LLAMA_RS_MTP_SEQ_ID) {
            return false;
        }
    }
    return true;
}

static void llama_rs_assign_tokens(
    std::vector<llama_token> & dst,
    const llama_token * tokens,
    size_t count) {
    if (count == 0) {
        dst.clear();
        return;
    }
    dst.assign(tokens, tokens + count);
}

extern "C" struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min) {
    if (!ctx_tgt || !ctx_dft || n_max <= 0 || n_min < 0 || n_min > n_max) {
        return nullptr;
    }

    try {
        auto wrapper = std::make_unique<llama_rs_mtp_speculative>();
        wrapper->params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        wrapper->params.draft.ctx_tgt = ctx_tgt;
        wrapper->params.draft.ctx_dft = ctx_dft;
        wrapper->params.draft.n_max = n_max;
        wrapper->params.draft.n_min = n_min;
        wrapper->params.draft.p_min = p_min;
        wrapper->batch = common_batch(ctx_tgt);

        wrapper->spec = common_speculative_init(wrapper->params, 1);
        if (!wrapper->spec) {
            return nullptr;
        }

        return wrapper.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec) {
    if (!spec) {
        return;
    }
    if (spec->spec) {
        common_speculative_free(spec->spec);
        spec->spec = nullptr;
    }
    delete spec;
}

extern "C" llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        common_speculative_begin(spec->spec, LLAMA_RS_MTP_SEQ_ID, spec->prompt);
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const struct llama_batch * batch) {
    if (!spec || !spec->spec || !batch) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    if (!llama_rs_mtp_batch_compatible(*batch)) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        spec->batch.clear();
        for (int32_t k = 0; k < batch->n_tokens; ++k) {
            const bool output = batch->logits ? batch->logits[k] != 0 : k == batch->n_tokens - 1;
            spec->batch.add(batch->token[k], batch->pos[k], LLAMA_RS_MTP_SEQ_ID, output);
        }
        return common_speculative_process(spec->spec, spec->batch)
            ? LLAMA_RS_STATUS_OK
            : LLAMA_RS_STATUS_EXCEPTION;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count) {
    if (!spec || !spec->spec || (!prompt_tokens && prompt_tokens_count > 0) ||
        !out_tokens_count || n_past < 0) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        if (spec->draft_pending) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        llama_rs_assign_tokens(spec->prompt, prompt_tokens, prompt_tokens_count);
        spec->draft.clear();
        spec->last_draft_len = 0;

        auto & params = common_speculative_get_draft_params(spec->spec, LLAMA_RS_MTP_SEQ_ID);
        params = {
            true,
            spec->params.draft.n_max,
            n_past,
            id_last,
            &spec->prompt,
            &spec->draft,
        };

        common_speculative_draft(spec->spec);

        *out_tokens_count = spec->draft.size();
        if (spec->draft.size() > out_tokens_capacity) {
            return LLAMA_RS_STATUS_ALLOCATION_FAILED;
        }
        if (!spec->draft.empty() && !out_tokens) {
            return LLAMA_RS_STATUS_INVALID_ARGUMENT;
        }
        if (!spec->draft.empty()) {
            std::memcpy(out_tokens, spec->draft.data(), spec->draft.size() * sizeof(llama_token));
        }
        spec->last_draft_len = spec->draft.size();
        spec->draft_pending = !spec->draft.empty();
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}

extern "C" llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted) {
    if (!spec || !spec->spec) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }
    if (!spec->draft_pending || n_accepted > spec->last_draft_len) {
        return LLAMA_RS_STATUS_INVALID_ARGUMENT;
    }

    try {
        common_speculative_accept(spec->spec, LLAMA_RS_MTP_SEQ_ID, n_accepted);
        spec->last_draft_len = 0;
        spec->draft_pending = false;
        return LLAMA_RS_STATUS_OK;
    } catch (...) {
        return LLAMA_RS_STATUS_EXCEPTION;
    }
}
