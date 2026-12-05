#pragma once

#include "llama.cpp/include/llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct llama_model;
struct llama_sampler;
struct llama_rs_mtp_speculative;
struct llama_vocab;

#include "wrapper_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

llama_rs_status llama_rs_json_schema_to_grammar(
    const char * schema_json,
    bool force_gbnf,
    char ** out_grammar);

struct llama_sampler * llama_rs_sampler_init_grammar(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_words,
    size_t num_trigger_words,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

struct llama_sampler * llama_rs_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab * vocab,
    const char * grammar_str,
    const char * grammar_root,
    const char ** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token * trigger_tokens,
    size_t num_trigger_tokens);

llama_rs_status llama_rs_sampler_accept(struct llama_sampler * sampler, llama_token token);

// Fit model/context params to device memory (wraps llama.cpp's common_fit_params).
// Returns common_params_fit_status as an int: 0 = success, 1 = failure, 2 = error.
int llama_rs_fit_params(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    const void * extra,
    enum ggml_log_level log_level);

struct llama_rs_device_memory_data {
    int64_t  total;
    int64_t  free;
    uint64_t model;
    uint64_t context;
    uint64_t compute;
    // Index in ggml's device registry (ggml_backend_dev_get), or -1 for the host entry and
    // for devices outside the registry (a tensor-parallel meta device).
    int32_t  device_index;
};

// Writes one entry per model device followed by the host/CPU entry.
// `out` must have room for at least llama_max_devices() + 1 entries.
// The estimate only counts the model's devices and the host, and llama.cpp aborts building a
// graph with weights on another device, so a tensor override placing weights in a non-host
// buffer of any other device returns LLAMA_RS_STATUS_OVERRIDE_OUTSIDE_MODEL_DEVICES. That
// check costs a vocabulary-only load, made only when such an override is set.
llama_rs_status llama_rs_get_device_memory_data(
    const char * path_model,
    const struct llama_model_params * mparams,
    const struct llama_context_params * cparams,
    struct llama_rs_device_memory_data * out,
    size_t out_capacity,
    size_t * out_count,
    enum ggml_log_level log_level);

// Writes the ggml device registry indices of the devices llama.cpp selects for the model
// with these parameters, in the model's device order (the order of the estimate's entries
// and of fit margins); -1 for a device outside the registry. Loads only the vocabulary.
// `out` must have room for at least llama_max_devices() entries.
llama_rs_status llama_rs_model_devices(
    const char * path_model,
    const struct llama_model_params * mparams,
    int32_t * out,
    size_t out_capacity,
    size_t * out_count,
    enum ggml_log_level log_level);

void llama_rs_memory_breakdown_print(const struct llama_context * ctx);

struct llama_rs_mtp_speculative * llama_rs_mtp_speculative_init(
    struct llama_context * ctx_tgt,
    struct llama_context * ctx_dft,
    int32_t n_max,
    int32_t n_min,
    float p_min);

void llama_rs_mtp_speculative_free(struct llama_rs_mtp_speculative * spec);

llama_rs_status llama_rs_mtp_speculative_begin(
    struct llama_rs_mtp_speculative * spec,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count);

llama_rs_status llama_rs_mtp_speculative_process(
    struct llama_rs_mtp_speculative * spec,
    const struct llama_batch * batch);

llama_rs_status llama_rs_mtp_speculative_draft(
    struct llama_rs_mtp_speculative * spec,
    llama_pos n_past,
    llama_token id_last,
    const llama_token * prompt_tokens,
    size_t prompt_tokens_count,
    llama_token * out_tokens,
    size_t out_tokens_capacity,
    size_t * out_tokens_count);

llama_rs_status llama_rs_mtp_speculative_accept(
    struct llama_rs_mtp_speculative * spec,
    uint16_t n_accepted);

void llama_rs_string_free(char * ptr);

#ifdef __cplusplus
}
#endif
