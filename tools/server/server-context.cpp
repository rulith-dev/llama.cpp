#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#define XXH_INLINE_ALL
#include "vendor/hash/xxhash/xxhash.h"
#include "base64.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cinttypes>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>
#include <thread>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// strixllama: CPU-side breakdown of one speculative pass (STRIX_SPEC_TIMING=1). A pass starts at the
// draft call; the line printed there covers the previous pass: the draft (its llama_decode calls
// included), the target decode, the catch-up decode inside common_speculative_process, the target
// sampling in sample_and_accept_n, and whatever is left, which is server bookkeeping.
struct strixllama_spec_timing {
    static bool enabled() { static const bool e = getenv("STRIX_SPEC_TIMING") && atoi(getenv("STRIX_SPEC_TIMING")); return e; }
    int64_t t_pass0 = 0, draft = 0, decode = 0, process = 0, sample = 0;
    // strixllama: where "other" goes - pre: update_slots entry to the draft call (slot bookkeeping,
    // checkpoints, batch assembly); post: post_decode less the sampling it already counts (accept,
    // process_token, responses); gap: between update_slots calls (the task queue, HTTP work)
    int64_t pre = 0, post = 0, gap = 0, t_enter = 0, t_exit = 0;
    int n_batch_tokens = 0;
    void begin_pass() {
        const int64_t now = ggml_time_us();
        if (t_pass0) {
            const int64_t pass = now - t_pass0;
            fprintf(stderr, "ST pass=%.1fms n=%d draft=%.1f decode=%.1f process=%.1f sample=%.1f other=%.1f pre=%.1f post=%.1f gap=%.1f\n",
                    pass / 1000.0, n_batch_tokens, draft / 1000.0, decode / 1000.0, process / 1000.0, sample / 1000.0,
                    (pass - draft - decode - process - sample) / 1000.0, pre / 1000.0, (post - sample) / 1000.0, gap / 1000.0);
        }
        t_pass0 = now; draft = decode = process = sample = 0; pre = post = gap = 0; n_batch_tokens = 0;
    }
};
static strixllama_spec_timing g_spec_timing;

// Owner diagnostics for one text slot. Record raw logits before grammar or sampler filtering.
static void glim_row(llama_context * ctx, int index, int pos, int row, int width, int proposal, int pick) {
    const float * z = llama_get_logits_ith(ctx, index);
    GGML_ASSERT(z);
    const int count = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    int a = 0, b = 1;
    if (z[b] > z[a]) {
        std::swap(a, b);
    }
    for (int i = 2; i < count; ++i) {
        if (z[i] > z[a]) {
            b = a;
            a = i;
        } else if (z[i] > z[b]) {
            b = i;
        }
    }
    fprintf(stderr, "GD row %d %d %d %d %d %d %.9g %d %.9g\n", pos, row, width, proposal, pick, a, z[a], b, z[b]);
}

// strixllama: a failing operator new reports the size it asked for and its call stack as module+offset before the
// std::bad_alloc surfaces as "bad allocation". That message alone could not tell an out-of-memory machine from a
// size computed out of garbage; on this machine it was the first (the commit limit, see docs/measuring.md).
#if defined(_WIN32)
#include <new.h>
static int strixllama_new_handler(size_t size) {
    // the stacks of the first few failures, then one line every 10 s with the count (issue #22: a retry that failed at
    // every step printed a 48-frame stack each time)
    static std::atomic<uint32_t> n_failed{0};
    static std::atomic<uint64_t> t_last{0};
    const uint32_t k   = ++n_failed;
    const uint64_t now = GetTickCount64();
    if (k > 4) {
        uint64_t last = t_last.load();
        if (now - last >= 10000 && t_last.compare_exchange_strong(last, now)) {
            fprintf(stderr, "NEW_FAILED size=%zu (0x%zx), %u failed allocations so far\n", size, size, (unsigned) k);
            fflush(stderr);
        }
        return 0;
    }
    t_last = now;
    void * frames[48];
    const USHORT n = CaptureStackBackTrace(1, 48, frames, nullptr);
    fprintf(stderr, "NEW_FAILED size=%zu (0x%zx)\n", size, size);
    for (USHORT i = 0; i < n; ++i) {
        HMODULE mod = nullptr;
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    (LPCSTR) frames[i], &mod) && mod) {
            GetModuleFileNameA(mod, name, MAX_PATH);
        }
        const char * base = strrchr(name, '\\');
        fprintf(stderr, "NEW_FAILED   #%u %s+0x%llx\n", (unsigned) i, base ? base + 1 : name,
                (unsigned long long) ((const char *) frames[i] - (const char *) mod));
    }
    fflush(stderr);
    return 0;
}
static const int strixllama_new_handler_installed = [] { _set_new_handler(strixllama_new_handler); return 1; }();
#endif

// strixllama: fault injection for the paths an exhausted commit limit takes (STRIX_FAULT=<site>:<n>: the n-th pass
// through <site> - ckpt, decode or post - throws std::bad_alloc). For tests of the error handling only.
static void strixllama_fault(const char * site) {
    static const std::string spec = [] { const char * e = getenv("STRIX_FAULT"); return std::string(e ? e : ""); }();
    const size_t colon = spec.find(':');
    if (colon == std::string::npos || spec.compare(0, colon, site) != 0) {
        return;
    }
    static int n = 0;
    if (++n == atoi(spec.c_str() + colon + 1)) {
        fprintf(stderr, "STRIX_FAULT: %s #%d throws std::bad_alloc\n", site, n);
        throw std::bad_alloc();
    }
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t decision_order = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    // strixllama: set while the batch's sub-batches are decoded: a slot that fails then keeps its tokens (drop_slot
    // would move the entries under the loop)
    bool decoding = false;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
        decoding          = false;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // strixllama: the tokens of one slot out of a batch that is still being built (the slot failed part way)
    void drop_slot(int32_t id_slot) {
        std::vector<token> keep;
        std::vector<float> keep_embd;
        for (const auto & t : tokens) {
            if (t.id_slot == id_slot) {
                continue;
            }
            token k = t;
            if (t.i_embd >= 0) {
                k.i_embd = (int32_t) (keep_embd.size() / n_embd);
                keep_embd.insert(keep_embd.end(), embd.begin() + (size_t) t.i_embd*n_embd, embd.begin() + (size_t) (t.i_embd + 1)*n_embd);
            }
            keep.push_back(k);
        }
        tokens.swap(keep);
        embd.swap(keep_embd);
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_decision_order(int32_t idx, int32_t order) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_order = order;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().decision_order = t.decision_order;
        }
    }
};

// strixllama: what the disk tier knows about a conversation's last answer across its trips to the store: whether its
// client drops answers (server_slot::tail_forks), and the answer's first tokens as generated (a hash of up to
// tail_hash_max), to compare the next request with. A conversation that leaves its slot files them under its tokens up
// to where that answer started (n_prompt_end); one loaded back finds them under its answer-start checkpoint's position.
// Memory only: a restarted server does not know, and writes the answer until the next request shows what it does
struct tail_known {
    bool     forks = false;
    int32_t  n     = 0;         // the answer tokens hashed
    uint64_t hash  = 0;
};

static constexpr int32_t tail_hash_max = 64;

static std::unordered_map<uint64_t, tail_known> & tail_forks_known() {
    static std::unordered_map<uint64_t, tail_known> known;
    return known;
}

static uint64_t tail_hash(const llama_tokens & text, int64_t p0, int32_t n) {
    return XXH3_64bits(text.data() + p0, (size_t) n*sizeof(llama_token));
}

static uint64_t tail_forks_key(const llama_tokens & text, int64_t n) {
    return XXH3_64bits(text.data(), (size_t) n*sizeof(llama_token)) ^ (uint64_t) n;
}

// strixllama: the draft length the manager's "Draft length" setting asks for, below the --spec-draft-n-max the server
// started with (the manager starts it with at least 3): STRIX_SPEC_DRAFT_CAP at start, POST /strix/spec while it runs.
// A change took a reload before, and a reload empties the slots and the RAM cache (10-09). 0: no drafting
static std::atomic<int> g_strix_draft_cap{ [] {
    const char * e = getenv("STRIX_SPEC_DRAFT_CAP");
    return e && *e ? std::max(0, atoi(e)) : INT_MAX;
}() };


struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // strixllama: speculative sampling (STRIX_SPEC_SAMPLING, see common_sampler_sample_and_accept_n_spec): when this
    // task's sampler allows it, the drafter draws the draft from q with spec_draft_rng and records q in spec_draft_q,
    // and the verification accepts by p / q with spec_verify_rng
    bool spec_sampling = false;
    common_speculative_sample_params spec_sample;   // its q is spec_draft_q (above)
    std::mt19937 spec_draft_rng;
    std::mt19937 spec_verify_rng;

    // strixllama: where the prompt chunk starts whose per-layer-embedding rows the last step announced (-1: none)
    int64_t ple_announced = -1;

    // strixllama: the length of the last prompt the slot processed, less a last token the next request re-renders (a
    // thinking prompt's, see think_tail); 0: none since it was cleared or loaded. The answer after it is the
    // conversation's main line only once the next request continues it (n_mainline)
    int64_t n_prompt_end = 0;
    // the conversation's last request went past its prompt's end and kept less than the answer: its client re-renders
    // answers (drops the reasoning, re-serializes a tool call, sends a cut one back), so the answer in the slot is
    // expected to be dropped as well
    bool tail_forks = false;
    // a conversation loaded back from the store without its last answer: that answer's first tokens as generated
    // (tail_known), which the next request is compared with
    int32_t  tail_n    = 0;
    uint64_t tail_hash_v = 0;

    // strixllama: the pool guard (pool_guard_on) holds this slot's prompt back until there are cells for it, or its
    // answer for a step
    bool pool_waiting = false;
    bool pool_paused  = false;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // strixllama: prompt length when persist_idle_slots() last decided about this slot, so it looks again
    // only once the conversation has changed
    int32_t n_tokens_persist_checked = -1;

    // strixllama: this slot's checkpoints whose bytes went back to the disk tier (see persist_idle_slots), and
    // the cache they are pinned in, so clearing the slot can let go of them
    server_prompt_cache::ckpt_paged_map ckpt_paged;
    server_prompt_cache * disk_cache = nullptr;

    // strixllama: disk tier version 3 - this conversation's runs of attention rows in the store (or on their way),
    // in position order from 0; they are written once and the next one starts where they end. Cleared whenever the
    // slot takes another conversation, cut when this one is rewound.
    mutable server_prompt_cache::disk_runs_state runs;

    // strixllama: when a run of this conversation last failed to gather (no memory, or the cache refused its rows);
    // the next try waits GATHER_RETRY_US (see persist_runs)
    mutable int64_t t_gather_failed_us = 0;
    static constexpr int64_t GATHER_RETRY_US = 30 * 1000000LL;

    void runs_truncate(llama_pos p) const {
        for (auto * v : { &runs.tgt, &runs.dft }) {
            while (!v->empty() && v->back().pos0 >= p) {
                v->pop_back();
            }
            if (!v->empty()) {
                v->back().n_use = std::min<int32_t>(v->back().n_use, p - v->back().pos0);
            }
        }
        if (runs.tokens.size() > (size_t) p) {
            runs.tokens.resize(p);
        }
    }

    // strixllama: hand the disk tier this conversation's rows it has not got, a run of disk_run positions at a time -
    // gathered out of the cache (~15 ms for 120 MB) and written once by the writer. With `leaving`, the rest goes
    // too, a run that ends short, and the recurrent state at the end: the conversation is about to leave the slot,
    // so the store brings all of it back. Nothing to do is success; false when it could not be handed over.
    bool persist_runs(server_prompt_cache & cache, bool leaving, bool wait) const {
        const uint64_t row_tgt = llama_strix_kv_row_size(ctx_tgt);
        const uint64_t row_dft = ctx_dft ? llama_strix_kv_row_size(ctx_dft) : 0;
        if (!cache.has_disk() || cache.disk_run <= 0 || row_tgt == 0 || (ctx_dft && row_dft == 0) || prompt.n_tokens() == 0) {
            return false;
        }
        // the text tokens, not get_tokens(): with a vision projector loaded every prompt is a media prompt to
        // get_tokens(), which aborts, although this one has no media in it
        const llama_tokens text = prompt.tokens.get_text_tokens();
        // strixllama (issue #31): a conversation with media in it goes too. Its rows go by cell (llama_strix_kv_get_cells) -
        // an image's cells share a position under M-RoPE - with where each cell is, and its tokens name each image by id
        // (disk_key). A text-only one goes as it always did: rows by position, named by its tokens
        const bool media = text.size() != (size_t) prompt.n_tokens();
        const llama_tokens key = media ? server_prompt_cache::disk_key(prompt.tokens) : text;
        if (cache.runs_lost(id)) {
            runs = {};                              // the store lost a run of ours: start over
        }
        // the runs hold only as far as the prompt still starts with the tokens they were written for: a rewind that
        // took another turn, a context shift, a reused cache chunk - wherever it differs, they are cut there
        {
            const llama_tokens & cur = key;
            const size_t lim = std::min(cur.size(), runs.tokens.size());
            const size_t same = (size_t) (std::mismatch(cur.begin(), cur.begin() + lim, runs.tokens.begin()).first - cur.begin());
            if (same < runs.tokens.size()) {
                runs_truncate((llama_pos) same);
            }
        }
        auto cover = [](const std::vector<server_prompt_cache::disk_run_ref> & v) {
            int64_t n = 0;
            for (const auto & r : v) {
                n += r.n_use;
            }
            return n;
        };
        // the positions both the prompt and the cache hold: a token just sampled is not in the cache yet. With media, the
        // tokens up to the cache's last position: an image's tokens share one position (M-RoPE) and take fewer than they are
        const int64_t n_tok    = prompt.n_tokens();
        auto live_of = [&](llama_context * ctx) -> int64_t {
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), id);
            if (!media) {
                return std::min<int64_t>(n_tok, pos_max + 1);
            }
            return pos_max < 0 ? 0 : (int64_t) server_prompt_cache::tokens_below_pos(prompt.tokens, pos_max + 1);
        };
        const int64_t live_tgt = live_of(ctx_tgt);
        // strixllama: only the conversation's main line (n_mainline): an answer the next request has not continued yet
        // waits - a client that drops the reasoning forks every one - and goes as the conversation leaves unless its
        // client is expected to drop it (tail_forks). STRIX_DISK_MAINLINE=0 writes all of it, as up to 0.3.1
        static const bool mainline = !getenv("STRIX_DISK_MAINLINE") || atoi(getenv("STRIX_DISK_MAINLINE")) != 0;
        const int64_t n_main  = !mainline || (leaving && !tail_forks) ? n_tok : n_mainline();
        if (mainline && leaving && !media && n_prompt_end > 0 && n_prompt_end <= (int64_t) text.size()) {
            auto & known = tail_forks_known();
            if (known.size() >= 4096) {
                known.clear();                      // a bound, not a cache policy: what is lost is relearnt in a turn
            }
            tail_known k;
            k.forks = tail_forks;
            k.n     = (int32_t) std::min<int64_t>(tail_hash_max, (int64_t) text.size() - n_prompt_end);
            k.hash  = k.n > 0 ? tail_hash(text, n_prompt_end, k.n) : 0;
            known[tail_forks_key(text, n_prompt_end)] = k;
        }
        const int64_t end_tgt = std::min<int64_t>(live_tgt, n_main);
        const int64_t end_dft = ctx_dft ? std::min<int64_t>(live_of(ctx_dft), n_main) : 0;

        auto new_tgt = runs.tgt;
        auto new_dft = runs.dft;
        std::vector<std::pair<std::pair<uint64_t, uint64_t>, std::vector<uint8_t>>> data;
        // strixllama (issue #22): a run gathered while the writer was busy was dropped again, and gathered again at the
        // next step, ~120 MB off the device each time; after a failed gather every step tried again and logged it, and
        // with the commit limit reached that wrote the log full. A save that neither waits nor leaves now holds its
        // runs back while the writer is busy, and for GATHER_RETRY_US after a failure
        bool held = false;
        auto gather = [&](llama_context * ctx, uint64_t row, std::vector<server_prompt_cache::disk_run_ref> & v, int64_t end) {
            for (int64_t p = cover(v); p < end; ) {
                const int64_t len = std::min<int64_t>(cache.disk_run, end - p);
                if (len < cache.disk_run && !leaving) {
                    break;                          // a run that is not full waits, unless the conversation leaves
                }
                if (!wait && !leaving && (cache.disk_busy() ||
                        (t_gather_failed_us != 0 && ggml_time_us() - t_gather_failed_us < GATHER_RETRY_US))) {
                    held = true;
                    return false;
                }
                std::vector<uint8_t> rows((size_t) (len * (int64_t) row));
                if (media ? !llama_strix_kv_get_cells(ctx, id, (int32_t) p, (int32_t) len, rows.data(), rows.size(), nullptr)
                          : !llama_strix_kv_get_rows(ctx, id, (llama_pos) p, (int32_t) len, rows.data(), rows.size())) {
                    return false;
                }
                const auto r = server_prompt_cache::make_run_ref(rows, (int32_t) p, (int32_t) len);
                v.push_back(r);
                data.push_back({ { r.hi, r.lo }, std::move(rows) });
                p += len;
            }
            return true;
        };
        try {
            if (!gather(ctx_tgt, row_tgt, new_tgt, end_tgt) || (ctx_dft && !gather(ctx_dft, row_dft, new_dft, end_dft))) {
                if (!held) {
                    t_gather_failed_us = ggml_time_us();
                    SLT_WRN(*this, "%s", "disk cache: the cache would not give up its rows; not writing them (again in 30 s)\n");
                }
                return false;
            }
        } catch (const std::bad_alloc &) {
            t_gather_failed_us = ggml_time_us();
            SLT_WRN(*this, "%s", "disk cache: not enough memory to gather a run; trying again in 30 s\n");
            return false;
        }
        t_gather_failed_us = 0;
        const int64_t n_entry = cover(new_tgt);
        if (n_entry == 0 || (data.empty() && !leaving)) {
            return true;
        }

        // leaving, with the runs up to the last position the cache holds: the recurrent state now is the state at the
        // entry's end (a token sampled last and not decoded is not in the entry; the next prompt brings it again)
        common_prompt_checkpoint end_ckpt;
        const common_prompt_checkpoint * end = nullptr;
        // the state now is the state at the entry's end only when the entry reaches the cache's end
        if (leaving && n_entry == live_tgt) {
            end_ckpt.update_pos(n_entry, llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id),
                                         llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id));
            try {
                end_ckpt.update_tgt(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (getenv("STRIX_STATE_HASH")) {
                    SLT_INF(*this, "STATE_HASH end state as it leaves: %zu bytes, %016llx (%lld tokens)\n", end_ckpt.data_tgt.size(),
                            (unsigned long long) XXH3_64bits(end_ckpt.data_tgt.data(), end_ckpt.data_tgt.size()), (long long) n_entry);
                    // DEV: STRIX_STATE_DUMP=<dir> also writes the whole state (KV included) as the conversation leaves
                    if (getenv("STRIX_STATE_DUMP")) {
                        std::vector<uint8_t> st(llama_state_seq_get_size_ext(ctx_tgt, id, 0));
                        llama_state_seq_get_data_ext(ctx_tgt, st.data(), st.size(), id, 0);
                        const std::string fn = std::string(getenv("STRIX_STATE_DUMP")) + "/leave_" + std::to_string(n_entry) + ".bin";
                        if (FILE * f = fopen(fn.c_str(), "wb")) {
                            fwrite(st.data(), 1, st.size(), f);
                            fclose(f);
                        }
                        SLT_INF(*this, "STATE_HASH whole as it leaves: %zu bytes, %016llx\n", st.size(),
                                (unsigned long long) XXH3_64bits(st.data(), st.size()));
                    }
                }
                end_ckpt.update_dft(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                common_speculative_get_state(spec, id, end_ckpt.data_spec);
                end = &end_ckpt;
            } catch (const std::bad_alloc &) {
                SLT_WRN(*this, "%s", "disk cache: not enough memory for the recurrent state; the entry ends at an earlier checkpoint\n");
            }
        }

        // the recurrent state is the part of a conversation that changes, so the store gets it only as the conversation
        // leaves: the state at the end; the last two checkpoints of its last prompt - just before its end, where a
        // regenerated answer or a template that drops the thinking goes back to, and for a short turn its last user
        // message; and before them one every disk_ckpt_step tokens, so a deeper rewind once the conversation is back
        // (an edited earlier message, an agent trimming old tool output) replays at most that much. Checkpoints the
        // store has already are named and count towards the spacing; nothing is written twice.
        std::set<const common_prompt_checkpoint *> writable;
        if (leaving) {
            int id_last = -1;
            for (const auto & c : prompt.checkpoints) {
                if (!c.data_tgt.empty() && c.n_tokens <= n_entry) {
                    id_last = std::max(id_last, c.id_task);
                }
            }
            for (auto it = prompt.checkpoints.rbegin(); it != prompt.checkpoints.rend() && writable.size() < 2; ++it) {
                if (!it->data_tgt.empty() && it->n_tokens <= n_entry && it->id_task == id_last) {
                    writable.insert(&*it);
                }
            }
            int64_t prev = -cache.disk_ckpt_step;          // the last checkpoint the entry keeps, in position order
            for (const auto & c : prompt.checkpoints) {
                if (c.n_tokens > n_entry || writable.count(&c)) {
                    continue;
                }
                if (c.n_tokens >= prev + cache.disk_ckpt_step) {
                    if (!c.data_tgt.empty()) {
                        writable.insert(&c);
                    }
                    prev = c.n_tokens;
                }
            }
        }

        // the entry's tokens: with media, those that end where an image does - a run of rows can end inside one, and the
        // rows past its tokens wait for the rest of it (the entry restores only to a checkpoint, which never cuts an image)
        server_tokens tokens = prompt.tokens.clone();
        tokens.keep_first(media ? server_prompt_cache::chunk_floor(prompt.tokens, (size_t) n_entry) : (size_t) n_entry);
        // and with media, where every row's cell is: read from the cache, which holds the whole conversation
        std::vector<server_prompt_cache::disk_cell_span> cells_tgt, cells_dft;
        if (media) {
            std::vector<llama_strix_kv_cell> cl;
            auto spans = [&](llama_context * ctx, int64_t n_rows, std::vector<server_prompt_cache::disk_cell_span> & out) {
                cl.resize((size_t) n_rows);
                if (n_rows > 0 && !llama_strix_kv_get_cells(ctx, id, 0, (int32_t) n_rows, nullptr, 0, cl.data())) {
                    return false;
                }
                out = server_prompt_cache::cell_spans(cl, prompt.tokens);
                return true;
            };
            if (!spans(ctx_tgt, n_entry, cells_tgt) || (ctx_dft && !spans(ctx_dft, cover(new_dft), cells_dft))) {
                t_gather_failed_us = ggml_time_us();
                SLT_WRN(*this, "%s", "disk cache: the cache would not say where this conversation's cells are; not writing it (again in 30 s)\n");
                return false;
            }
        }
        const size_t n_new = data.size();
        if (!cache.persist_runs(id, tokens, prompt.checkpoints, writable, &ckpt_paged, end, row_tgt, row_dft, new_tgt, new_dft,
                                std::move(data), wait, std::move(cells_tgt), std::move(cells_dft))) {
            return false;
        }
        runs.tgt = std::move(new_tgt);
        runs.dft = std::move(new_dft);
        runs.tokens.assign(key.begin(), key.begin() + std::min<size_t>(key.size(), (size_t) cover(runs.tgt)));
        if (leaving || n_new > 0) {
            SLT_INF(*this, "disk cache: %zu new runs handed over, %lld of %lld tokens in runs (draft %lld)%s%s\n", n_new,
                    (long long) n_entry, (long long) n_tok, (long long) cover(runs.dft), media ? ", by cell (media)" : "",
                    end ? ", with the state at the end" : "");
        }
        return true;
    }

    // strixllama: `ram` also keeps the state in the RAM tier (upstream's behaviour); `wait` blocks while the
    // disk writer's queue is full instead of letting the disk copy go. The disk tier gets its own copy through
    // a background writer, and only when it has not got this conversation, or a longer one, already - so the
    // main loop pays for gathering the state out of the KV cache (~0.1 s for 2.3 GiB) and nothing more.
    bool prompt_save(server_prompt_cache & prompt_cache, bool ram = true, bool wait = true) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        bool to_disk = prompt_cache.has_disk() && prompt_cache.disk_wants(prompt);

        // a save that would not wait for the writer skips the gather too when the writer has a job waiting
        if (to_disk && !ram && !wait && prompt_cache.disk_busy()) {
            return false;
        }

        // strixllama: disk tier version 3 - the store gets the rows it has not got and the recurrent state at the end,
        // never the whole state; the RAM tier below still takes a short conversation whole
        bool queued_runs = false;
        if (to_disk && llama_strix_kv_row_size(ctx_tgt) > 0 && (!ctx_dft || llama_strix_kv_row_size(ctx_dft) > 0)) {
            queued_runs = persist_runs(prompt_cache, /* leaving = */ true, wait);
            to_disk = false;
            if (!ram) {
                return queued_runs;
            }
        }

        // a checkpoint handed back to the disk tier has no bytes here, and the RAM tier would keep it that way
        const bool paged = std::any_of(prompt.checkpoints.begin(), prompt.checkpoints.end(),
                                       [](const common_prompt_checkpoint & c) { return c.data_tgt.empty(); });

        auto * cur = ram && !paged ? prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft) : nullptr;
        if (cur == nullptr && !to_disk) {
            return queued_runs;
        }

        const int64_t t0 = ggml_time_us();
        std::vector<uint8_t> tmp_tgt;
        std::vector<uint8_t> tmp_dft;
        if (cur == nullptr) {
            try {
                tmp_tgt.resize(cur_size_tgt);
                tmp_dft.resize(cur_size_dft);
            } catch (const std::bad_alloc &) {
                SRV_WRN(" - disk cache: not enough memory to gather %.3f MiB of state\n", cur_size / (1024.0 * 1024.0));
                return false;
            }
        }
        uint8_t * dst_tgt = cur ? cur->data.main.data() : tmp_tgt.data();
        uint8_t * dst_dft = cur ? cur->data.drft.data() : tmp_dft.data();
        const int64_t t1 = ggml_time_us();
        llama_state_seq_get_data_ext(ctx_tgt, dst_tgt, cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (ctx_dft) {
            llama_state_seq_get_data_ext(ctx_dft, dst_dft, cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        if (cur) {
            common_speculative_get_state(spec, id, cur->data.spec);
        }
        const int64_t t2 = ggml_time_us();

        bool queued = false;
        if (to_disk) {
            if (cur) {
                // the RAM tier keeps its buffers; the writer gets copies
                queued = prompt_cache.persist(prompt, std::vector<uint8_t>(cur->data.main), std::vector<uint8_t>(cur->data.drft), wait, &ckpt_paged);
            } else {
                queued = prompt_cache.persist(prompt, std::move(tmp_tgt), std::move(tmp_dft), wait, &ckpt_paged);
            }
        }
        const int64_t t3 = ggml_time_us();

        SLT_INF(*this, "saved %d tokens (%.3f GiB): buffers %.0f ms, gather %.0f ms, hand-off %.0f ms%s%s\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0 * 1024.0),
                (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t3 - t2) / 1000.0,
                cur ? ", kept in RAM" : "", to_disk ? (queued ? ", queued for disk" : ", disk writer busy") : "");

        return cur != nullptr || queued || queued_runs;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens,
                     const std::function<void(size_t)> & make_room_for = nullptr) {
        // strixllama: when an entry is about to replace this slot's conversation, the old one's pins go, its block
        // bookkeeping goes, and room is made in the pool for the whole entry
        bool replaced = false;
        auto before_restore = [&](size_t n_tokens) {
            replaced = true;
            prompt_cache.ckpt_release(ckpt_paged);
            n_tokens_persist_checked = -1;
            runs = {};
            if (make_room_for) {
                make_room_for(n_tokens);
            }
        };
        // an entry restored from the disk tier leaves its checkpoints there, pinned for this slot like paged-out ones,
        // and one of version 3 its runs, which the slot writes on from
        std::vector<uint8_t> spec_state;
        bool res = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id, before_restore, &ckpt_paged, &runs, &spec_state);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }
        // the drafter carries the target's row of the last position into the next batch: the restored conversation's,
        // or none (an entry stored without it), never the one this slot held before
        if (replaced) {
            common_speculative_set_state(spec, id, spec_state);
        }
        // strixllama: where the restored conversation's last answer started, and what its client does with answers, if a
        // slot filed it as the conversation left (tail_forks_known): its answer-start checkpoint came back with it
        if (replaced) {
            n_prompt_end = 0;
            tail_forks   = false;
            tail_n       = 0;
            tail_hash_v  = 0;
            const auto & known = tail_forks_known();
            if (res && !known.empty() && prompt.tokens.get_text_tokens().size() == prompt.tokens.size()) {
                const llama_tokens & text = prompt.tokens.get_text_tokens();
                for (const auto & c : prompt.checkpoints) {
                    if (c.n_tokens <= n_prompt_end || c.n_tokens > (int64_t) text.size()) {
                        continue;
                    }
                    const auto it = known.find(tail_forks_key(text, c.n_tokens));
                    if (it != known.end()) {
                        n_prompt_end = c.n_tokens;
                        tail_forks   = it->second.forks;
                        tail_n       = it->second.n;
                        tail_hash_v  = it->second.hash;
                    }
                }
            }
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();

        n_tokens_persist_checked = -1;
        if (disk_cache) {
            disk_cache->ckpt_release(ckpt_paged);
        }
        ckpt_paged.clear();
        runs = {};
        n_prompt_end = 0;
        tail_forks   = false;
        tail_n       = 0;
        tail_hash_v  = 0;
    }

    // strixllama: the leading tokens known to be the conversation's main line - a prompt is, as it is processed; the
    // answer after it only once the next request continues it. The disk tier is given only these (persist_runs)
    int64_t n_mainline() const {
        const int64_t n = prompt.n_tokens();
        if (state == SLOT_STATE_STARTED || state == SLOT_STATE_PROCESSING_PROMPT || n_prompt_end <= 0) {
            return n;
        }
        return std::min<int64_t>(n, n_prompt_end);
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    // strixllama (issue #18): a sampled draft on one generating conversation is the table's length (2) or one more,
    // whichever gives more tokens a second here. Each pass of either length shows whether its first two positions
    // were accepted (acc1, acc2, running means); a pass of the longer one also shows the third given the first two
    // (acc3) and costs its own time (ms[1] against ms[0]). Tokens a pass: 1 + acc1 + acc2, plus acc2 * acc3 for the
    // longer one. Kept across the slot's requests: a conversation's next request is the same kind of text
    // The length holds for a block of passes: each switch rebuilds the verify graph (another shape), and passes
    // alternating between lengths measured the longer one ~30 ms dearer than it is. The first passes of a block are
    // not timed.
    struct spec_len_stats {
        double acc1 = 0, acc2 = 0, acc3 = 0, ms[2] = { 0, 0 };
        int    n_acc = 0, n_acc3 = 0, n_ms[2] = { 0, 0 };
        int    block = 0, block_arm = 0, block_left = 0, block_untimed = 0;
    } spec_len;
    int     spec_len_arm = -1; // this pass: 0 the table's length, 1 one more, -1 not chosen here
    int64_t spec_len_t   = 0;  // when this slot's previous pass ended (0: none to time from)
    int     spec_len_used[2] = { 0, 0 };

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        ple_announced  = -1;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_draft_q.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();
        spec_len_arm = -1;
        spec_len_t   = 0;
        spec_len_used[0] = spec_len_used[1] = 0;
        // the previous request's statistics stay as a start, at the weight of a few passes: a chat that turns from code
        // to prose kept code's acceptance of the third position for hundreds of passes
        spec_len.n_acc     = std::min(spec_len.n_acc, 16);
        spec_len.n_acc3    = std::min(spec_len.n_acc3, 16);
        spec_len.n_ms[0]   = std::min(spec_len.n_ms[0], 8);
        spec_len.n_ms[1]   = std::min(spec_len.n_ms[1], 8);
        spec_len.block_left = 0;

        n_predict_max = -1;

        pool_waiting = false;
        pool_paused  = false;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        inp_embd.clear();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.order.empty() || !other_slot.task->decision.order.empty()) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        // STRIX_STATE_HASH: the slot's state after every prompt batch, to find the first batch where two runs part
        // (debugging only)
        if (getenv("STRIX_STATE_HASH") && prompt.n_tokens() > 0) {
            for (const llama_state_seq_flags fl : { (llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, (llama_state_seq_flags) 0 }) {
                std::vector<uint8_t> st(llama_state_seq_get_size_ext(ctx_tgt, id, fl));
                llama_state_seq_get_data_ext(ctx_tgt, st.data(), st.size(), id, fl);
                SLT_INF(*this, "STATE_HASH batch %s: %016llx at %d tokens\n", fl ? "recurrent" : "whole",
                        (unsigned long long) XXH3_64bits(st.data(), st.size()), prompt.n_tokens());
            }
        }

        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
            if (spec_len_used[0] + spec_len_used[1] > 0) {
                SLT_INF(*this, "draft length: %d passes at the table's, %d at one more (acc %.2f %.2f %.2f, %.1f / %.1f ms a pass)\n",
                        spec_len_used[0], spec_len_used[1], spec_len.acc1, spec_len.acc2, spec_len.acc3, spec_len.ms[0], spec_len.ms[1]);
            }
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.runs   = runs;                         // strixllama: the same rows, so the same runs
        {
            std::vector<uint8_t> spec_state;         // and the drafter's carried row of them
            common_speculative_get_state(spec, id, spec_state);
            common_speculative_set_state(spec, other.id, spec_state);
        }
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;
    bool glim_trace = false;

    mtmd_context * mctx = nullptr;
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    bool has_cap_tts() const {
        return mctx != nullptr && mtmd_gen_audio_get_info(mctx).type != MTMD_GEN_AUDIO_TYPE_NONE;
    }

    bool has_cap_chat() const {
        return mctx == nullptr || mtmd_helper_model_can_chat(ctx_tgt, mctx);
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    // strixllama: the draft length when several conversations generate (STRIX_SPEC_ADAPT=0: the STRIX_SPEC_DRAFT_BY_SLOTS
    // table). A draft position pays when the tokens its acceptance adds outweigh what the longer verify costs, and both
    // vary with the text: on prose four conversations made the most tokens with one draft each and lost 16% with two,
    // on repetitive text eight made 58% more with two than without (homogeneous prompts), and on eight distinct real
    // tasks two conversations did best with three, four with two, eight with one (10-12). The verify's cost depends on
    // how many experts the conversations' tokens share, and the drafter cuts a draft short where it is unsure. So each
    // cap is judged by what it did on this server: per number of generating conversations and cap, running means of a
    // step's time and of the tokens the step produced. A cap not yet seen there is tried first, one not seen for 256
    // steps again, in probing blocks of a few steps; otherwise the best holds for a block of 16 steps, and moves only for
    // one 3% ahead. One conversation keeps the table (and issue #18's choice)
    struct spec_adapt_t {
        static constexpr int NG = 9;   // generating conversations 2 .. 8 (more count as 8)
        static constexpr int ND = 4;   // caps 0 .. 3
        double  ms[NG][ND]  = {};      // a step's time, running mean
        double  tok[NG][ND] = {};      // the tokens it produced, running mean
        int     n[NG][ND]   = {};
        int64_t at[NG][ND]  = {};      // the step it was last measured in
        int64_t step    = 0;
        int     d       = -1;          // the cap in force
        int     d_ng    = 0;           // for this many generating conversations
        int     left    = 0;           // steps it still holds
        bool    probing = false;
        int     untimed = 0;           // steps not measured after a change of shape (the new shape's graph is built)
        // the step being measured
        int64_t t0 = 0;
        int64_t t_gen0 = 0;            // tokens generated before it, all slots
        int     t_ng = 0, t_d = -1, t_gen_rows = 0;
        bool    t_pure = false;
    } spec_adapt;

    static bool spec_adapt_on() {
        static const bool on = !getenv("STRIX_SPEC_ADAPT") || atoi(getenv("STRIX_SPEC_ADAPT")) != 0;
        return on;
    }

    static int spec_adapt_dbg() {
        static const int v = getenv("STRIX_SPEC_ADAPT_DEBUG") ? atoi(getenv("STRIX_SPEC_ADAPT_DEBUG")) : 0;
        return v;
    }

    int64_t spec_adapt_tokens_so_far() const {
        int64_t n = 0;
        for (const auto & sl : slots) {
            n += sl.stats.n_gen;
        }
        return n;
    }

    // a step starts (pre_decode)
    void spec_adapt_tick() {
        auto & sa = spec_adapt;
        sa.t0 = ggml_time_us();
        sa.t_gen0 = spec_adapt_tokens_so_far();
        sa.t_pure = false;
        sa.t_ng = 0;
        sa.t_d = -1;
        sa.t_gen_rows = 0;
        sa.step++;
    }

    // the step's last post_decode is done: measured if it carried only generation rows, under a chosen cap (not idle
    // time between requests, not a prompt's prefill)
    void spec_adapt_done() {
        auto & sa = spec_adapt;
        if (sa.t0 <= 0 || !sa.t_pure || sa.t_ng < 2 || sa.t_d < 0 || sa.t_d >= spec_adapt_t::ND) {
            return;
        }
        if (sa.untimed > 0) {
            sa.untimed--;
            return;
        }
        const double  ms  = (ggml_time_us() - sa.t0) / 1e3;
        const int64_t tok = spec_adapt_tokens_so_far() - sa.t_gen0;
        if (tok <= 0 || tok > 64 * sa.t_ng) {
            return;                    // a slot was reset in between
        }
        double & m = sa.ms[sa.t_ng][sa.t_d];
        double & t = sa.tok[sa.t_ng][sa.t_d];
        int    & n = sa.n[sa.t_ng][sa.t_d];
        // a stall (another program, a disk read) is not this cap's time
        if (ms < 2000.0 && (n < 4 || ms < 3.0 * m)) {
            n = std::min(n + 1, 24);
            m += (ms - m) / n;
            t += ((double) tok - t) / n;
            sa.at[sa.t_ng][sa.t_d] = sa.step;
        }
    }

    // the draft cap for this step when ng (>= 2) conversations generate; table_d: the table's value (a start)
    int spec_adapt_choose(int ng, int d_max, int table_d) {
        auto & sa = spec_adapt;
        ng = std::min(ng, spec_adapt_t::NG - 1);
        d_max = std::min(d_max, spec_adapt_t::ND - 1);
        if (sa.left > 0 && sa.d_ng == ng && sa.d >= 0 && sa.d <= d_max) {
            sa.left--;
            sa.t_ng = ng;
            sa.t_d = sa.d;
            return sa.d;
        }
        double tp[spec_adapt_t::ND];
        for (int d = 0; d <= d_max; ++d) {
            tp[d] = sa.n[ng][d] >= 2 ? sa.tok[ng][d] / sa.ms[ng][d] : -1.0;
        }
        const int d_prev = (sa.d_ng == ng && sa.d >= 0 && sa.d <= d_max) ? sa.d : std::min(std::max(table_d, 0), d_max);
        // a cap to probe: one never measured here, else the stalest one past 256 steps
        int probe = -1;
        for (int d = 0; d <= d_max && probe < 0; ++d) {
            if (sa.n[ng][d] < 2) {
                probe = d;
            }
        }
        if (probe < 0) {
            int64_t oldest = 256;
            for (int d = 0; d <= d_max; ++d) {
                if (d != d_prev && sa.step - sa.at[ng][d] > oldest) {
                    oldest = sa.step - sa.at[ng][d];
                    probe = d;
                }
            }
        }
        int d_new = d_prev;
        if (probe < 0) {
            int d_best = d_prev;
            for (int d = 0; d <= d_max; ++d) {
                if (tp[d] > tp[d_best]) {
                    d_best = d;
                }
            }
            if (tp[d_prev] <= 0.0 || tp[d_best] > 1.03 * tp[d_prev]) {
                d_new = d_best;        // clearly ahead: near the line the measurements' noise decides
            }
        }
        const int d_go = probe >= 0 ? probe : d_new;
        if (spec_adapt_dbg()) {
            SRV_INF("spec adapt: %d generating, tok/ms %.4f %.4f %.4f %.4f -> cap %d%s (step %lld)\n", ng,
                    tp[0], d_max >= 1 ? tp[1] : -1.0, d_max >= 2 ? tp[2] : -1.0, d_max >= 3 ? tp[3] : -1.0, d_go,
                    probe >= 0 ? " (probe)" : "", (long long) sa.step);
        }
        if (d_go != sa.d || ng != sa.d_ng) {
            sa.untimed = 1;
        }
        sa.probing = probe >= 0;
        sa.d    = d_go;
        sa.d_ng = ng;
        sa.left = sa.probing ? 3 : 15;
        sa.t_ng = ng;
        sa.t_d  = d_go;
        return d_go;
    }

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // strixllama: the pool guard (pool_guard_on) - the last get_available_slot() found no room for the prompt; steps in
    // a row where every busy conversation waited for cells
    bool pool_deferred = false;
    int  n_pool_stalls = 0;
    // strixllama (issue #28): since when a slot has been busy with nothing of it in the steps (0: not), and whether that
    // was said
    int64_t t_busy_empty_us   = 0;
    bool    busy_empty_warned = false;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy() {
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        if (!params_base.n_ubatch_explicit && params_base.n_ubatch == 512 && params_base.n_batch > 512 &&
                !params_base.embedding && common_get_gguf_info(params_base.model.path).arch == "nemochonk") {
            params_base.n_ubatch = std::min(2048, params_base.n_batch);
            SRV_INF("NemoChonk default n_ubatch = %d\n", params_base.n_ubatch);
        }

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);
        char arch[64] = {};
        const bool glim = params_base.n_parallel == 1 && llama_model_n_layer(model_tgt) == 52 &&
            llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) > 0 &&
            !strcmp(arch, "muse-glimmer") && llama_model_n_embd(model_tgt) == 6656;
        glim_trace = glim && getenv("GLIM_DRAFT_TRACE") && atoi(getenv("GLIM_DRAFT_TRACE"));
        if (glim && common_log_get_jsonl() && getenv("GLIM_PLAN")) {
            common_memory_breakdown_print(ctx_tgt);
            LOG_JSON("glim_batch", common_json({{"batch", llama_n_batch(ctx_tgt)}, {"ubatch", llama_n_ubatch(ctx_tgt)}}));
        }

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);

            // strixllama: STRIX_PROMPT_CACHE_DIR / STRIX_PROMPT_CACHE_MIB add a disk tier under the RAM cache
            // (tools/manager.py sets them from the "disk prompt cache" switch)
            if (const char * dir = getenv("STRIX_PROMPT_CACHE_DIR"); dir && *dir) {
                const char * mib = getenv("STRIX_PROMPT_CACHE_MIB");
                // a state is only meaningful to the model that computed it, and two quants of one model - or two
                // fine-tunes of one base at one quant - have identical state shapes, so the restore would take the
                // other's without a word. The directory is named after the model: what it is, and which file.
                uint64_t fp = 1469598103934665603ull;
                auto mix = [&fp](const void * p, size_t n) {
                    for (size_t i = 0; i < n; ++i) { fp ^= ((const uint8_t *) p)[i]; fp *= 1099511628211ull; }
                };
                char desc[256] = { 0 };
                llama_model_desc(model_tgt, desc, sizeof(desc));
                mix(desc, strlen(desc));
                const uint64_t n_params = llama_model_n_params(model_tgt);
                const uint64_t n_bytes  = llama_model_size(model_tgt);
                mix(&n_params, sizeof(n_params));
                mix(&n_bytes, sizeof(n_bytes));
                {
                    std::error_code ec;
                    const std::string & path = params_base.model.path;
                    const uint64_t fsize = (uint64_t) std::filesystem::file_size(path, ec);
                    const int64_t  mtime = (int64_t) std::filesystem::last_write_time(path, ec).time_since_epoch().count();
                    mix(path.data(), path.size());
                    mix(&fsize, sizeof(fsize));
                    mix(&mtime, sizeof(mtime));
                }
                char tag[32];
                snprintf(tag, sizeof(tag), "m%016llx", (unsigned long long) fp);
                // the writer wakes the main loop after each job: it sleeps once every slot is idle, and a block write
                // that found the queue full, or the checkpoints that just landed, would otherwise wait for a request
                prompt_cache->disk_on_written = [this]() {
                    server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                    task.id = queue_tasks.get_new_id();
                    queue_tasks.post(std::move(task));
                };
                // version 3 where both contexts serve rows by position, else version 2; the store keeps no older one.
                // Version 3 is numbered 4 since 0.2.8 (see SPC_V3), so its entries from 0.2.7 and before go
                const uint64_t row_tgt = llama_strix_kv_row_size(ctx_tgt);
                const uint64_t row_dft = ctx_dft ? llama_strix_kv_row_size(ctx_dft) : 0;
                const bool rows = row_tgt > 0 && (!ctx_dft || row_dft > 0);
                // issue #31: an image's rows are good only for the projector that encoded it, and the settings that decide
                // its tokens: a conversation stored with images through another comes back only up to its first image
                uint64_t media_fp = 0;
                if (mctx != nullptr) {
                    uint64_t mf = 1469598103934665603ull;
                    auto mmix = [&mf](const void * p, size_t n) {
                        for (size_t i = 0; i < n; ++i) { mf ^= ((const uint8_t *) p)[i]; mf *= 1099511628211ull; }
                    };
                    std::error_code ec;
                    const std::string & mpath = params_base.mmproj.path;
                    const uint64_t msize  = (uint64_t) std::filesystem::file_size(mpath, ec);
                    const int64_t  mmtime = (int64_t) std::filesystem::last_write_time(mpath, ec).time_since_epoch().count();
                    const int32_t  mopts[4] = { (int32_t) params_base.image_min_tokens, (int32_t) params_base.image_max_tokens,
                                                params_base.mmproj_use_gpu ? 1 : 0, (int32_t) params_base.flash_attn_type };
                    mmix(mpath.data(), mpath.size());
                    mmix(&msize, sizeof(msize));
                    mmix(&mmtime, sizeof(mmtime));
                    mmix(mopts, sizeof(mopts));
                    media_fp = mf | 1;                      // never 0, which says none
                }
                prompt_cache->set_disk(dir, mib ? std::max(1, atoi(mib)) : 16384, mctx != nullptr, tag, rows ? 4 : 2,
                                       rows ? row_tgt : 0, rows ? row_dft : 0, media_fp);
                for (auto & slot : slots) {
                    slot.disk_cache = prompt_cache.get();
                }
            }
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            char tokenizer_pre[32] = {};
            llama_model_meta_val_str(model_tgt, "tokenizer.ggml.pre", tokenizer_pre, sizeof(tokenizer_pre));
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* allow_video           */ mctx ? mtmd_helper_support_video(mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* qwen4_reasoning_effort */ std::string(tokenizer_pre) == "qwen4"
            };
            chat_params.model_settings_effort =
                common_chat_templates_source(chat_params.tmpls.get()).find("[MODEL_SETTINGS]") != std::string::npos;

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning");
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // strixllama: how many positions of `tokens` a slot's conversation can hand over - attention rows and the
    // recurrent state with them. The slot the prompt goes to keeps its state where it stands, so a prompt that only
    // appends to its conversation keeps all it shares; any other slot hands over a checkpoint (or, idle and standing
    // exactly there, its current state). One token is always left to process.
    int64_t restore_point(const server_slot & s, const server_tokens & tokens, bool own) const {
        if (s.prompt.tokens.empty() || tokens.empty()) {
            return 0;
        }
        const int64_t lcp = (int64_t) s.prompt.tokens.get_common_prefix(tokens);
        const int64_t n   = s.prompt.n_tokens();
        if (lcp == n && lcp < (int64_t) tokens.size() && (own || !s.is_processing())) {
            return lcp;
        }
        int64_t best = 0;
        for (const auto & c : s.prompt.checkpoints) {
            if (c.n_tokens <= lcp && c.n_tokens < (int64_t) tokens.size() && c.n_tokens > best) {
                best = c.n_tokens;
            }
        }
        return best;
    }

    // strixllama: the other slot (idle or busy) whose conversation hands `tokens` the most positions
    server_slot * best_prefix_source(const server_slot & dst, const server_tokens & tokens, int64_t & n_best) {
        server_slot * best = nullptr;
        n_best = 0;
        for (auto & s : slots) {
            if (&s == &dst) {
                continue;
            }
            const int64_t n = restore_point(s, tokens, false);
            if (n > n_best) {
                n_best = n;
                best   = &s;
            }
        }
        return best;
    }

    // strixllama: the first n positions of another slot's conversation, brought into dst: its attention rows through
    // the host (llama_strix_kv_get/set_rows, 4096 positions at a time), and the recurrent state at n from its
    // checkpoint there - or from the slot itself when it is idle and stands at n. A prefix another conversation has
    // already computed - a shared system prompt, the point a sub-agent forks from - is then read instead of computed
    // again: tens of milliseconds for 10K positions against ~10 s of prefill. False, and dst emptied, on failure.
    // strixllama: whether this server's caches can hand rows by position between slots at all (llama_strix_kv_*)
    bool can_copy_rows() const {
        return llama_strix_kv_row_size(ctx_tgt) > 0 && (!ctx_dft || llama_strix_kv_row_size(ctx_dft) > 0);
    }

    // strixllama: whether copy_prefix could take the first n positions of src (rows by position hold no image)
    bool can_copy_prefix(const server_slot & src, int64_t n) const {
        if (n <= 0 || !can_copy_rows() || n > (int64_t) src.prompt.n_tokens()) {
            return false;
        }
        const auto media = src.prompt.tokens.find_next_media_chunk(0);
        return media.first == nullptr || (int64_t) media.second >= n;
    }

    bool copy_prefix(server_slot & dst, server_slot & src, int64_t n) {
        const size_t row_tgt = llama_strix_kv_row_size(ctx_tgt);
        const size_t row_dft = ctx_dft ? llama_strix_kv_row_size(ctx_dft) : 0;
        if (!can_copy_prefix(src, n)) {
            return false;
        }
        const int64_t t0 = ggml_time_us();

        common_prompt_checkpoint own;
        common_prompt_checkpoint * ck = nullptr;
        for (auto & c : src.prompt.checkpoints) {
            if (c.n_tokens == n) {
                ck = &c;
            }
        }
        if (ck == nullptr) {
            if (src.is_processing() || (int64_t) src.prompt.n_tokens() != n) {
                return false;
            }
            own.update_pos(n, llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), src.id),
                              llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), src.id));
            own.update_tgt(ctx_tgt, src.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            own.update_dft(ctx_dft, src.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            common_speculative_get_state(spec.get(), src.id, own.data_spec);
            ck = &own;
        } else if (ck->data_tgt.empty()) {             // handed back to the disk tier while its slot was idle
            if (!prompt_cache || !prompt_cache->ckpt_page_in(src.prompt.tokens, src.ckpt_paged, *ck)) {
                return false;
            }
        }

        llama_tokens text = src.prompt.tokens.get_text_tokens();
        text.resize((size_t) n);

        dst.prompt_clear();
        bool ok = llama_strix_kv_alloc(ctx_tgt, dst.id, text.data(), (int32_t) n) &&
                  (!ctx_dft || llama_strix_kv_alloc(ctx_dft, dst.id, text.data(), (int32_t) n));
        // the rows go device to device, queued behind the graphs (nothing waited for); through the host only when
        // a cache cannot do that (or STRIX_COPY_ROWS_HOST=1, for comparing the two)
        static const bool host_only = getenv("STRIX_COPY_ROWS_HOST") && atoi(getenv("STRIX_COPY_ROWS_HOST")) != 0;
        bool on_device = ok && !host_only && llama_strix_kv_copy_rows(ctx_tgt, src.id, dst.id, 0, (int32_t) n) &&
                         (!ctx_dft || llama_strix_kv_copy_rows(ctx_dft, src.id, dst.id, 0, (int32_t) n));
        std::vector<uint8_t> buf;
        for (int64_t p0 = 0; ok && !on_device && p0 < n; p0 += 4096) {
            const int32_t k = (int32_t) std::min<int64_t>(4096, n - p0);
            buf.resize(row_tgt * k);
            ok = llama_strix_kv_get_rows(ctx_tgt, src.id, (llama_pos) p0, k, buf.data(), buf.size()) &&
                 llama_strix_kv_set_rows(ctx_tgt, dst.id, (llama_pos) p0, k, buf.data(), k);
            if (ok && ctx_dft) {
                buf.resize(row_dft * k);
                ok = llama_strix_kv_get_rows(ctx_dft, src.id, (llama_pos) p0, k, buf.data(), buf.size()) &&
                     llama_strix_kv_set_rows(ctx_dft, dst.id, (llama_pos) p0, k, buf.data(), k);
            }
        }
        ok = ok && llama_state_seq_set_data_ext(ctx_tgt, ck->data_tgt.data(), ck->data_tgt.size(), dst.id,
                                                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck->data_tgt.size();
        ok = ok && (!ctx_dft || ck->data_dft.empty() ||
                    llama_state_seq_set_data_ext(ctx_dft, ck->data_dft.data(), ck->data_dft.size(), dst.id,
                                                 LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck->data_dft.size());
        if (!ok) {
            SLT_WRN(dst, "could not copy %" PRId64 " positions from slot %d; processing the prompt instead\n", n, src.id);
            dst.prompt_clear();
            return false;
        }
        common_speculative_set_state(spec.get(), dst.id, ck->data_spec);

        dst.prompt.tokens = src.prompt.tokens.clone();
        dst.prompt.tokens.keep_first((size_t) n);
        dst.prompt.checkpoints.clear();
        dst.prompt.checkpoints.push_back(*ck);         // a rewind to it works here too
        dst.prompt.checkpoints.back().id_task = -1;

        SLT_INF(dst, "copied %" PRId64 " positions from slot %d (%s, %.3f GiB, %s) in %.0f ms\n", n, src.id,
                ck == &own ? "its state" : "its checkpoint", (double) n * (row_tgt + row_dft) / (1024.0 * 1024.0 * 1024.0),
                on_device ? "on the device" : "through the host", (ggml_time_us() - t0) / 1000.0);
        return true;
    }

    // strixllama: a prompt whose prefix a busy slot is computing right now - sub-agents started together with one
    // system prompt - waits until that slot is past its anchor there (the last user message of its prompt, which always
    // gets a checkpoint, and with STRIX_CKPT_ANCHORS the first), then copies it (copy_prefix) instead of computing it a
    // second time alongside. The
    // same GPU does the work either way: the waiting prompt starts no later, and the one it waits for finishes sooner.
    // STRIX_PREFIX_WAIT=0 turns it off.
    bool wait_for_prefix(server_task & task) {
        static const bool on = !getenv("STRIX_PREFIX_WAIT") || atoi(getenv("STRIX_PREFIX_WAIT")) != 0;
        task.wait_slot = -1;
        if (!on || task.tokens.empty() || task.type != SERVER_TASK_TYPE_COMPLETION || task.id_slot != -1 || task.is_parent() ||
                params_base.n_ctx_checkpoints <= 0 || !can_copy_rows()) {
            return false;
        }
        if (task.wait_t0 != 0 && ggml_time_us() - task.wait_t0 > 120 * 1000 * 1000) {
            SRV_WRN("task %d waited two minutes for another slot's prefix; processing it instead\n", task.id);
            return false;
        }
        const auto media = task.tokens.find_next_media_chunk(0);
        int64_t n_now = 0;                             // what is on offer already
        for (const auto & s : slots) {
            n_now = std::max(n_now, restore_point(s, task.tokens, !s.is_processing()));
        }
        for (const auto & s : slots) {
            if ((s.state != SLOT_STATE_STARTED && s.state != SLOT_STATE_PROCESSING_PROMPT) || !s.task) {
                continue;
            }
            const int64_t lcp = (int64_t) s.task->tokens.get_common_prefix(task.tokens);
            const auto & spans = s.task->params.message_spans;
            int64_t anchor = -1;
            for (const int64_t p : { ckpt_anchors() ? (int64_t) spans.first_user_message_pos() : -1, (int64_t) spans.last_user_message_pos() }) {
                if (p > 0 && p <= lcp && p < (int64_t) task.tokens.size() && p > anchor) {
                    anchor = p;
                }
            }
            if (anchor < n_now + 1024 || (int64_t) s.prompt.n_tokens() > anchor ||
                    (media.first != nullptr && (int64_t) media.second < anchor)) {
                continue;                              // not worth a wait, already there, or no copy of it could follow
            }
            task.wait_slot = s.id;
            task.wait_n    = anchor;
            if (task.wait_t0 == 0) {
                task.wait_t0 = ggml_time_us();
                SRV_INF("task %d waits for slot %d to reach %" PRId64 " tokens of the prefix they share (%" PRId64 " on offer now)\n",
                        task.id, s.id, anchor, n_now);
            }
            return true;
        }
        return false;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                // a busy slot is returned untouched, the caller defers the task
                if (ret->is_processing()) {
                    return ret;
                }

                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            }
        }

        // strixllama: agents run several sessions on one long system prompt, so any two of them share most of their
        // tokens, and the slot sharing the most with a prompt was often another session's. Taking it cut that
        // session's own history - its task, answers and tool results - while f_keep stayed above 0.75 (the system
        // prompt was most of the slot), and the session then processed all of it again on its next step: six agents
        // on four slots went back to the system prompt on nearly every step. A slot takes a prompt for what it holds
        // only when the prompt continues it - keeps all that was last asked there, less the few tokens a template
        // renders differently once the answer is in the history: a next turn, a next agent step, a regenerate.
        // Anything else goes to a free slot, else the least recently used one (below), and the part it shares with
        // any slot is copied in (copy_prefix). The exception keeps the old choice: a shared part worth keeping that
        // cannot be copied (an image in it). STRIX_SLOT_BY_SIMILARITY=1: upstream's choice by similarity.
        static const bool by_similarity = [] {
            const char * e = getenv("STRIX_SLOT_BY_SIMILARITY");
            return e != nullptr && atoi(e) != 0;
        }();
        if (task.id_slot == -1 && slot_prompt_similarity != 0.0f && !by_similarity) {
            server_slot * best = nullptr;
            size_t lcp_best = 0;
            size_t lcp_own  = 0;
            for (server_slot & slot : slots) {
                if (slot.is_processing() || slot.prompt.tokens.empty()) {
                    continue;
                }
                const size_t lcp = slot.prompt.tokens.get_common_prefix(task.tokens);
                if (lcp > lcp_best) {
                    lcp_best = lcp;
                    best     = &slot;
                }
                const size_t n_last = slot.task_prev ? slot.task_prev->tokens.size() : slot.prompt.tokens.size();
                // issue #19: with the slot's own sampled tokens of an earlier answer counted as the splice keeps them
                const size_t lcp_cont = std::max(lcp, splice_own_keep(slot, task));
                if (lcp_cont > lcp_own && lcp_cont + 16 >= n_last) {
                    lcp_own = lcp_cont;
                    ret     = &slot;
                } else if (lcp >= 4096) {
                    SLT_INF(slot, "shares %zu tokens (%zu with the splice) of its %zu last prompt tokens: not continued\n",
                            lcp, lcp_cont, n_last);
                }
            }
            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot: the prompt continues it (%zu of its %d tokens kept)\n", lcp_own, ret->prompt.n_tokens());
            } else if (best != nullptr) {
                const int64_t n_shared = restore_point(*best, task.tokens, false);
                if (n_shared >= 256 && !can_copy_prefix(*best, n_shared)) {
                    ret = best;
                    update_cache = lcp_best < best->prompt.tokens.size() / 2;
                    SLT_INF(*ret, "selected slot: %" PRId64 " shared tokens that cannot be copied\n", n_shared);
                }
            }
            if (ret == nullptr) {
                for (server_slot & slot : slots) {
                    if (!slot.is_processing() && slot.prompt.tokens.empty()) {
                        ret = &slot;
                        update_cache = true;
                        SLT_INF(slot, "%s", "selected free slot; a shared prefix is copied in\n");
                        break;
                    }
                }
            }
        } else if (slot_prompt_similarity != 0.0f) {
            // find the slot that has at least n% prompt similarity
            float f_sim_best = 0;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                // strixllama: a slot named by id that holds nothing has nothing to keep - 0/0 here was a NaN, which
                // compares false, so such a slot skipped the prompt cache and a long conversation sent back to its
                // emptied slot was processed again from its first token instead of read back from the disk tier
                const float f_keep = ret->prompt.tokens.empty() ? 0.0f :
                    (f_sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            f_sim_best, slot_prompt_similarity, f_keep);
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }

                // strixllama: the slot that shares the most holds another conversation, a quarter or more of which
                // would be cut: a free slot takes the prompt instead, the shared part is copied into it (copy_prefix
                // below), and that conversation stays where it is. The free slot still looks in the RAM and disk
                // tiers (update_cache), which may hold more of this prompt than the shared part. Not when the shared
                // part could not be copied (an image in it) and is worth keeping: then it is cut from that slot
                const int64_t n_shared = restore_point(*ret, task.tokens, false);
                if (task.id_slot == -1 && f_keep < 0.75f && (n_shared < 256 || can_copy_prefix(*ret, n_shared))) {
                    for (server_slot & slot : slots) {
                        if (!slot.is_processing() && slot.prompt.tokens.empty()) {
                            SLT_INF(slot, "free slot taken instead of slot %d (f_keep = %.3f); the shared prefix is copied\n", ret->id, f_keep);
                            ret = &slot;
                            update_cache = true;
                            break;
                        }
                    }
                }
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == nullptr) {
            const auto free_slots = get_free_slots(1, -1);

            if (!free_slots.empty()) {
                ret = free_slots[0];

                SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt.n_tokens(), ret->t_last_used);

                update_cache = true;
            }
        }

        if (ret) {
            // strixllama: a slot named by id can be busy; its KV is not to be swapped from the cache under a running
            // generation - the task is deferred once this returns
            if (ret->is_processing()) {
                return ret;
            }

            // strixllama: another slot's conversation - idle or busy - that hands this prompt more positions than the
            // chosen slot keeps (copy_prefix): found first, so that making room does not purge it
            int64_t n_src = 0;
            server_slot * src = task.type == SERVER_TASK_TYPE_COMPLETION ? best_prefix_source(*ret, task.tokens, n_src) : nullptr;

            // room for this prompt and a margin to generate into, before anything is restored
            const size_t margin = task.params.n_predict > 0 ? (size_t) std::min<int32_t>(task.params.n_predict, 32768) : 4096;
            if (task.type == SERVER_TASK_TYPE_COMPLETION) {
                // strixllama: with the pool guard the prompt starts only when it fits beside what the busy conversations
                // will hold, and waits in the queue until then; the conversation it would copy from stays only if that
                // fits as well
                if (pool_guard_on() && params_base.kv_unified && !task.is_parent() && pool_any_busy()) {
                    const int64_t need = (int64_t) task.tokens.size() + pool_answer_room(task_n_predict(task));
                    if (!pool_fits(need, ret, src)) {
                        if (src == nullptr || !pool_fits(need, ret, nullptr)) {
                            pool_deferred = true;
                            return nullptr;
                        }
                        src   = nullptr;
                        n_src = 0;
                    }
                    make_room(*ret, (size_t) need, src, /* future = */ true);
                }
                if (!make_room(*ret, task.tokens.size() + margin, src) && src != nullptr && src != ret && !src->is_processing()) {
                    // issue #19: the pool cannot hold this prompt beside the conversation it would copy from (the only
                    // idle one): the prompt takes that conversation's slot and continues from their shared prefix,
                    // instead of a copy (no cells), a disk restore (no cells) and the whole prompt computed
                    SLT_INF(*ret, "no room beside slot %d to copy %" PRId64 " shared tokens: the prompt takes slot %d itself\n",
                            src->id, n_src, src->id);
                    ret          = src;
                    src          = nullptr;
                    n_src        = 0;
                    update_cache = false;
                    make_room(*ret, task.tokens.size() + margin, nullptr);
                }
            }

            update_cache = update_cache && prompt_cache;

            // cache prompts only for the tasks that reuse them
            update_cache = update_cache && !task.is_stateless();

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                // an entry longer than the prompt (an edit deep in a long conversation) needs room for all of it
                if (!ret->prompt_load(*prompt_cache, task.tokens, [&](size_t n_entry) { make_room(*ret, n_entry + margin, src); })) {
                    ret->prompt_clear();
                }

                prompt_cache->update();

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }

            if (src != nullptr) {
                int64_t n_own = restore_point(*ret, task.tokens, true);
                // issue #30: the slot's conversation (its own, or one just read back from the disk tier) holds the model's
                // own tokens of its answers, which the splice keeps (launch_slot_with_task): they count as kept here too
                const int64_t n_kept = (int64_t) splice_own_keep(*ret, task);
                if (n_kept > n_own && n_kept == ret->prompt.n_tokens() && n_kept < (int64_t) task.tokens.size()) {
                    n_own = n_kept;
                }
                if (n_src >= n_own + 256) {
                    // what the slot holds goes to the prompt cache first: its own conversation, or the entry the
                    // load just took out of the RAM tier (entries leave it when they are restored)
                    if (!ret->prompt.tokens.empty() && prompt_cache) {
                        ret->prompt_save(*prompt_cache);
                        prompt_cache->update();
                    }
                    copy_prefix(*ret, *src, n_src);
                }
            }
        }

        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    // strixllama: conversations stay in their slots - with a unified KV the cells are allocated at load, so
    // keeping one costs nothing until the pool is actually full (run with --no-cache-idle-slots, which stops
    // upstream from saving and clearing every idle slot on each new task). They reach disk here instead: in
    // blocks, whenever the server is idle and one has grown by disk_block tokens since it was last written.
    // A restart then loses at most a block, and evicting a conversation later costs nothing. The main loop
    // pays for the gather; a background thread writes, and only what changed.
    void persist_idle_slots() {
        if (!prompt_cache || !prompt_cache->has_disk() || prompt_cache->disk_block <= 0) {
            return;
        }
        for (auto & slot : slots) {
            const int32_t n = slot.prompt.n_tokens();
            if (slot.is_processing() || n == 0 || slot.n_tokens_persist_checked == n) {
                continue;
            }
            const bool rows = llama_strix_kv_row_size(slot.ctx_tgt) > 0 && (!slot.ctx_dft || llama_strix_kv_row_size(slot.ctx_dft) > 0);
            if (!rows && slot.prompt.tokens.get_text_tokens().size() != (size_t) n) {
                slot.n_tokens_persist_checked = n;          // media: version 2 does not store it (version 3 does, by cell)
                continue;
            }
            // version 3: the runs the conversation filled while it was busy and the writer turned away; the rest,
            // and the recurrent state, only when it leaves its slot - nothing is written twice
            if (rows) {
                if (slot.persist_runs(*prompt_cache, /* leaving = */ false, /* wait = */ false)) {
                    slot.n_tokens_persist_checked = n;
                }
                continue;
            }
            const size_t block   = (size_t) prompt_cache->disk_block;
            const size_t stored  = prompt_cache->disk_covered(slot.prompt.tokens, /* with_jobs = */ false);
            const size_t pending = prompt_cache->disk_covered(slot.prompt.tokens, /* with_jobs = */ true);
            if ((size_t) n < stored + block) {
                slot.n_tokens_persist_checked = n;          // on disk to within a block: settled until it grows
                continue;
            }
            if ((size_t) n < pending + block) {
                continue;                                   // a write in flight covers it: look again when it lands
            }
            // queued or not, the writer wakes the loop when its current job is done and this runs again, so a
            // save the queue turned away - or one that failed - is retried rather than forgotten
            slot.prompt_save(*prompt_cache, /* ram = */ false, /* wait = */ false);
        }
        // checkpoints are cold data - only a rewind reads one - so those the store holds leave memory; a
        // warm conversation of 79K tokens otherwise keeps 3.4 GB of them in system RAM
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.checkpoints.empty()) {
                continue;
            }
            const uint64_t freed = prompt_cache->ckpt_page_out(slot.prompt.tokens, slot.prompt.checkpoints, slot.ckpt_paged);
            if (freed > 0) {
                SLT_INF(slot, "handed %.3f GiB of checkpoints back to the disk tier\n", freed / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    // strixllama: the pool guard. The unified KV pool is shared by every conversation, and upstream fails every
    // request of a step that does not fit in it, and clears their caches: on 2026-09-28 eight agents held ~870K tokens
    // in a 680K pool and seven failed at once. With the guard (STRIX_POOL_GUARD=0: as upstream)
    // - a prompt starts only when it fits beside what the busy conversations will hold - their prompts and a reserve
    //   for their answers - once the idle ones are on disk; until then it waits in the queue, holding no slot
    // - a prompt's next piece and an answer's next tokens go into a step only as far as there are cells; otherwise
    //   they wait for another conversation to finish
    // - when every busy conversation waits for cells, the one that arrived last gives way: a prompt with an error a
    //   client may retry, an answer by ending as if its context were full
    static bool pool_guard_on() {
        static const bool on = !getenv("STRIX_POOL_GUARD") || atoi(getenv("STRIX_POOL_GUARD")) != 0;
        return on;
    }

    static constexpr int64_t POOL_STEP_MARGIN = 16;   // cells a step leaves free
    static constexpr int64_t POOL_ANSWER_KEEP = 64;   // cells a prompt piece leaves each answer being generated

    // the reserve for an answer: 8192 tokens (STRIX_POOL_ANSWER_ROOM, for tests), less when the request allows less
    static int64_t pool_answer_room(int32_t n_predict) {
        static const int64_t room = getenv("STRIX_POOL_ANSWER_ROOM") ? std::max(atoi(getenv("STRIX_POOL_ANSWER_ROOM")), 16) : 8192;
        return n_predict > 0 ? std::min<int64_t>(n_predict, room) : room;
    }

    int32_t task_n_predict(const server_task & task) const {
        return task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;
    }

    // the cells a conversation will hold: an idle one what it holds, a busy one its whole prompt and the reserve for
    // its answer - an eighth of it more once the answer has outgrown it
    int64_t pool_future(const server_slot & s) const {
        const int64_t n = s.prompt.n_tokens();
        if (!s.is_processing() || !s.task) {
            return n;
        }
        if (s.state == SLOT_STATE_GENERATING) {
            const int64_t room = pool_answer_room(-1);
            int64_t r = std::max<int64_t>(room - (int64_t) s.stats.n_gen, room / 8);
            if (s.n_predict_max > 0) {
                r = std::min<int64_t>(r, std::max<int64_t>((int64_t) s.n_predict_max - s.stats.n_gen, 0));
            }
            return n + r;
        }
        return std::max<int64_t>(n, s.task->n_tokens()) + pool_answer_room(s.n_predict_max);
    }

    bool pool_any_busy() const {
        return std::any_of(slots.begin(), slots.end(), [](const server_slot & s) { return s.is_processing(); });
    }

    // whether `need` more cells fit beside what the busy conversations will hold, the idle ones but `keep` on disk and
    // `target`'s own cells replaced
    bool pool_fits(int64_t need, const server_slot * target = nullptr, const server_slot * keep = nullptr) const {
        int64_t used = 0;
        for (const auto & s : slots) {
            if (&s == target) {
                continue;
            }
            if (s.is_processing()) {
                used += pool_future(s);
            } else if (&s == keep) {
                used += s.prompt.n_tokens();
            }
        }
        return used + need <= (int64_t) llama_n_ctx(ctx_tgt);
    }

    // cells of the unified pool no conversation holds
    int64_t pool_free() const {
        int64_t used = 0;
        for (const auto & s : slots) {
            used += s.prompt.n_tokens();
        }
        return (int64_t) llama_n_ctx(ctx_tgt) - used;
    }

    // strixllama: before `target` takes a prompt of `need` tokens, free least recently used idle slots - on
    // disk first - until the other conversations and this one fit in the unified pool. Kept conversations can
    // fill it, and a restore from the cache needs free cells: without them it fails and the whole prompt is
    // processed instead, where the decode path would only have purged idle slots once prefill ran out.
    // With `future` a busy conversation counts for what it will hold (pool_future). False: they do not fit.
    bool make_room(const server_slot & target, size_t need, const server_slot * keep = nullptr, bool future = false) {
        if (!params_base.kv_unified) {
            return true;
        }
        const size_t n_pool = llama_n_ctx(ctx_tgt);
        while (true) {
            size_t used = 0;
            for (const auto & slot : slots) {
                if (&slot != &target) {
                    used += future ? (size_t) pool_future(slot) : (size_t) slot.prompt.n_tokens();
                }
            }
            if (used + need <= n_pool) {
                return true;
            }
            server_slot * victim = nullptr;
            for (auto & slot : slots) {
                if (&slot == &target || &slot == keep || slot.is_processing() || slot.prompt.n_tokens() == 0) {
                    continue;
                }
                if (!victim || slot.t_last_used < victim->t_last_used) {
                    victim = &slot;
                }
            }
            if (!victim) {
                return false;                               // the rest are busy (see pool_guard_on)
            }
            if (prompt_cache && prompt_cache->has_disk()) {
                victim->prompt_save(*prompt_cache, /* ram = */ false, /* wait = */ true);
            }
            SRV_INF("making room for %zu tokens (pool %zu, other slots %zu): purging slot %d with %d tokens\n",
                    need, n_pool, used, victim->id, victim->prompt.n_tokens());
            victim->prompt_clear();
        }
    }

    // the pool is full: free the least recently used idle slot, on disk first if the disk tier lacks it
    // (upstream purged the first idle slot it found, and did not save it)
    bool try_clear_idle_slots() {
        if (!params_base.kv_unified) {
            return false;
        }

        server_slot * victim = nullptr;
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                continue;
            }
            if (!victim || slot.t_last_used < victim->t_last_used) {
                victim = &slot;
            }
        }
        if (!victim) {
            return false;
        }
        if (prompt_cache && prompt_cache->has_disk()) {
            victim->prompt_save(*prompt_cache, /* ram = */ false, /* wait = */ true);
        }
        SRV_WRN("purging slot %d with %zu tokens\n", victim->id, victim->prompt.tokens.size());
        victim->prompt_clear();
        return true;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // strixllama: a conversation's next request (a tool call's follow-up, an agent step, the next chat turn) sends the
    // model's own answer back as text. The chat template renders that text byte for byte as it was generated, but
    // tokenizing it again does not always give the tokens the model sampled (a word it produced in two pieces comes
    // back as one), so the cached prefix stopped inside the answer and everything after the nearest checkpoint - the
    // reasoning and the calls - was processed again: 7K of a 7.8K-token follow-up for two web searches, 5.7K tokens of
    // a 31K chat turn (10-08/09). When the text after the common prefix starts with the text of the slot's own
    // remaining tokens, those tokens are kept as they are and only the text after them is tokenized again; the slot
    // continues where its answer ended. The tokens the model sees are the ones it produced, which is what its cache
    // holds. The cut falls at a token of the slot's own on a character boundary, or after an image; at least 16
    // tokens. Images go along: one of the slot's is kept where the prompt has the same image (by its id) at the same
    // place, and the prompt's images after the cut - a screenshot with every turn - follow as they came. The template
    // also trims an answer's content, so whitespace the model ended it with is missing from the text: when all the
    // slot has left is whitespace and the text continues with the end of the turn, the slot keeps it too.
    // strixllama: how many of the slot's tokens splice_own_tokens would keep for this prompt (the common prefix plus
    // the slot's own tokens whose text the prompt continues with), 0 when it would not splice. The same walk as
    // splice_own_tokens, nothing changed; slot selection uses it (issue #19: the raw common prefix stops inside an
    // earlier answer whose sampled tokens differ from the re-tokenized text, and the slot lost its own next step)
    size_t splice_own_keep(const server_slot & slot, const server_task & task) {
        if (!server_splice_own_on() || !task.params.cache_prompt || slot.prompt.tokens.empty() || task.tokens.empty()) {
            return 0;
        }
        return server_tokens_own_walk(ctx_tgt, slot.prompt.tokens, task.tokens, /* with_cuts = */ false).keep;
    }

    // STRIX_SPLICE_OWN=0: off.
    void splice_own_tokens(server_slot & slot, server_task & task) {
        static const bool on = !getenv("STRIX_SPLICE_OWN") || atoi(getenv("STRIX_SPLICE_OWN")) != 0;
        if (!on || !task.params.cache_prompt || slot.prompt.tokens.empty() || task.tokens.empty()) {
            return;
        }
        const server_tokens & ct = slot.prompt.tokens; // indexed: get_tokens() refuses prompts that may hold media
        const server_tokens & pt = task.tokens;
        const size_t k = ct.get_common_prefix(pt);
        if (k == 0 || ct.size() <= k || pt.size() <= k) {
            return;
        }
        const auto n_media = [](const server_tokens & t, size_t i) {
            return (size_t) mtmd_input_chunk_get_n_tokens(t.find_chunk(i).get());
        };
        // the prompt after the common prefix in runs: text (its text built only as far as it is read) or one media chunk
        struct run {
            size_t      b, e;
            bool        media;
            std::string text;
            size_t      n_text; // tokens of the run in text so far
        };
        std::vector<run> runs;
        for (size_t i = k; i < pt.size(); ) {
            const bool media = pt[i] == LLAMA_TOKEN_NULL;
            size_t e = i;
            if (media) {
                e = i + n_media(pt, i);
            } else {
                while (e < pt.size() && pt[e] != LLAMA_TOKEN_NULL) {
                    ++e;
                }
            }
            runs.push_back({ i, e, media, std::string(), i });
            i = e;
        }
        const auto text_to = [&](run & x, size_t n) {
            while (x.text.size() < n && x.n_text < x.e) {
                x.text += common_token_to_piece(ctx_tgt, pt[x.n_text++], true);
            }
            return x.text.size() >= n;
        };
        // walk the slot's remaining tokens along the prompt; at a cut, n_keep of them are kept and the prompt resumes
        // in run r_keep at off_keep
        std::vector<size_t> media_at; // for each of the slot's images kept, where the prompt's copy of it starts
        size_t i = k, r = 0, off = 0, n_keep = 0, r_keep = 0, off_keep = 0;
        while (i < ct.size() && r < runs.size()) {
            if (ct[i] == LLAMA_TOKEN_NULL) {
                // an image of the slot's: the prompt must have the same one next, after the whole of its text run
                size_t rm = r;
                if (!runs[rm].media) {
                    text_to(runs[rm], std::string::npos);
                    if (off != runs[rm].text.size() || ++rm >= runs.size() || !runs[rm].media) {
                        break;
                    }
                }
                const mtmd_input_chunk * a = ct.find_chunk(i).get();
                const mtmd_input_chunk * b = pt.find_chunk(runs[rm].b).get();
                const size_t n = mtmd_input_chunk_get_n_tokens(a);
                if (n != mtmd_input_chunk_get_n_tokens(b) ||
                        std::string(mtmd_input_chunk_get_id(a)) != std::string(mtmd_input_chunk_get_id(b))) {
                    break;
                }
                media_at.push_back(runs[rm].b);
                i += n;
                r = rm + 1;
                off = 0;
                n_keep   = i - k;
                r_keep   = r;
                off_keep = 0;
                continue;
            }
            run & x = runs[r];
            if (x.media) {
                break;
            }
            const std::string piece = common_token_to_piece(ctx_tgt, ct[i], true);
            if (piece.empty() || !text_to(x, off + piece.size()) || x.text.compare(off, piece.size(), piece) != 0) {
                break;
            }
            off += piece.size();
            ++i;
            if (text_to(x, off + 1) && ((unsigned char) x.text[off] & 0xC0) == 0x80) {
                continue; // inside a multi-byte character: not a place to cut
            }
            n_keep   = i - k;
            r_keep   = r;
            off_keep = off;
        }
        // the trimmed end of an answer: whitespace only left in the slot, the end of the turn next in the text
        bool ws_tail = false;
        if (i < ct.size() && k + n_keep == i && r == r_keep && r_keep < runs.size() && !runs[r_keep].media &&
                text_to(runs[r_keep], off_keep + 1)) {
            bool all_ws = true;
            for (size_t j = i; j < ct.size() && all_ws; ++j) {
                const std::string piece = ct[j] == LLAMA_TOKEN_NULL ? std::string() : common_token_to_piece(ctx_tgt, ct[j], true);
                all_ws = !piece.empty() && piece.find_first_not_of(" \t\r\n") == std::string::npos;
            }
            bool turn_end = false;
            for (const llama_token eog : { llama_vocab_eot(vocab), llama_vocab_eos(vocab) }) {
                if (eog == LLAMA_TOKEN_NULL) {
                    continue;
                }
                const std::string piece = common_token_to_piece(ctx_tgt, eog, true);
                turn_end = turn_end || (!piece.empty() && text_to(runs[r_keep], off_keep + piece.size()) &&
                                        runs[r_keep].text.compare(off_keep, piece.size(), piece) == 0);
            }
            if (all_ws && turn_end) {
                n_keep  = ct.size() - k;
                ws_tail = true;
            }
        }
        if ((!ws_tail && n_keep < 16) || n_keep == 0) {
            return;
        }
        // after the kept tokens: the rest of a run cut inside its text, tokenized again, then the prompt's runs as they are
        std::string rest_text;
        size_t r_next = r_keep;
        if (r_keep < runs.size() && !runs[r_keep].media && off_keep > 0) {
            text_to(runs[r_keep], std::string::npos);
            rest_text = runs[r_keep].text.substr(off_keep);
            r_next    = r_keep + 1;
        }
        if (rest_text.empty() && r_next >= runs.size()) {
            return; // nothing of the prompt after them
        }
        // the new tail after the common prefix, its images copied before the prompt lets go of them
        struct item {
            llama_token           tok;
            mtmd::input_chunk_ptr media;
        };
        std::vector<item> tail;
        size_t n_tail = 0;
        const auto add_media = [&](size_t at) {
            tail.push_back({ LLAMA_TOKEN_NULL, mtmd::input_chunk_ptr(mtmd_input_chunk_copy(pt.find_chunk(at).get())) });
            n_tail += n_media(pt, at);
        };
        const auto add_tok = [&](llama_token t) {
            tail.push_back({ t, nullptr });
            n_tail++;
        };
        // the slot's own tokens; its images from the prompt, which has their data (the slot may hold placeholders)
        for (size_t j = k, m = 0; j < k + n_keep; ) {
            if (ct[j] == LLAMA_TOKEN_NULL) {
                add_media(media_at[m]);
                j += n_media(pt, media_at[m++]);
            } else {
                add_tok(ct[j++]);
            }
        }
        if (!rest_text.empty()) {
            for (const llama_token t : common_tokenize(ctx_tgt, rest_text, false, true)) {
                add_tok(t);
            }
        }
        for (size_t j = r_next < runs.size() ? runs[r_next].b : pt.size(); j < pt.size(); ) {
            if (pt[j] == LLAMA_TOKEN_NULL) {
                const size_t n = n_media(pt, j);
                add_media(j);
                j += n;
            } else {
                add_tok(pt[j++]);
            }
        }
        if ((int64_t) (k + n_tail) >= (int64_t) slot.n_ctx) {
            return;
        }
        const size_t n_before = pt.size();
        const size_t n_img = media_at.size();
        task.tokens.keep_first(k); // pt[k] is text here, so the common prefix ends at a chunk boundary
        for (auto & it : tail) {
            if (it.media) {
                task.tokens.push_back(it.media.get());
            } else {
                task.tokens.push_back(it.tok);
            }
        }
        if (task.params.message_delims) {
            task.params.message_spans = task.tokens.find_message_spans(*task.params.message_delims);
        }
        SLT_INF(slot, "own tokens kept: %zu more of its %zu (common prefix %zu%s%s); prompt %zu -> %zu tokens\n",
                n_keep, ct.size(), k, ws_tail ? ", trimmed whitespace" : "",
                n_img ? (", " + std::to_string(n_img) + " image(s) with them").c_str() : "", n_before, task.tokens.size());
    }

    // strixllama (issue #18): STRIX_SPEC_LEN_ADAPT=0 keeps the sampled table's length (2.4.1 - 0.5.5)
    static bool spec_len_on() {
        static const bool on = !getenv("STRIX_SPEC_LEN_ADAPT") || atoi(getenv("STRIX_SPEC_LEN_ADAPT")) != 0;
        return on;
    }

    // the table's length (0) or one more (1), for a block of SPEC_LEN_BLOCK passes: the one with more tokens a second.
    // Tokens a pass: 1 + acc1 + acc2 for the shorter, plus acc2 * acc2 / acc1 for the longer - the third position
    // accepted as often after the second as the second after the first, which came within 0.05 of the measurement on
    // code, an agent and prose (10-10). The longer pass's time over the shorter's: 1.14 at short contexts (12-14%
    // measured on all three), rising with the context to 1.30 at 85K (one more position 18.5 ms there,
    // docs/decode-budget.md). Times measured while it runs went stale - a length not chosen is not timed again - and
    // kept code at the short draft, so they only go to the log. Nothing is spent finding out: acc1 and acc2 show in
    // every pass
    static constexpr int    SPEC_LEN_BLOCK   = 32;
    static constexpr int    SPEC_LEN_UNTIMED = 2;
    static int choose_spec_len(server_slot & slot) {
        auto & st = slot.spec_len;
        if (st.block_left <= 0) {
            ++st.block;
            int arm = 0;
            if (st.n_acc >= 16 && st.acc1 > 0.0) {
                const double ctx   = (double) slot.prompt.n_tokens();
                const double ratio = 1.14 + 0.16 * std::min(ctx / 85000.0, 1.5);
                const double tok0  = 1.0 + st.acc1 + st.acc2;
                const double tok1  = tok0 + st.acc2 * std::min(1.0, st.acc2 / st.acc1);
                // the longer draft only when it is clearly ahead: near the line the estimate's error decides
                arm = tok1 / ratio > 1.02 * tok0 ? 1 : 0;
            }
            st.block_untimed = arm != st.block_arm ? SPEC_LEN_UNTIMED : 0;
            st.block_arm  = arm;
            st.block_left = SPEC_LEN_BLOCK;
        }
        st.block_left--;
        return st.block_arm;
    }

    // a pass's outcome: the acceptance of its positions and the time since the slot's previous pass
    static void note_spec_len(server_slot & slot, size_t n_accepted) {
        auto & st = slot.spec_len;
        const int arm = slot.spec_len_arm;
        const int64_t t = ggml_time_us();
        if (arm < 0) {
            slot.spec_len_t = 0;
            return;
        }
        const auto mean = [](double & m, double x, int & n, int window) {
            n++;
            m += (x - m) / std::min(n, window);
        };
        mean(st.acc1, n_accepted >= 1 ? 1.0 : 0.0, st.n_acc, 128);
        st.n_acc--; // counted once for the pass, below
        mean(st.acc2, n_accepted >= 2 ? 1.0 : 0.0, st.n_acc, 128);
        if (arm == 1 && n_accepted >= 2) {
            mean(st.acc3, n_accepted >= 3 ? 1.0 : 0.0, st.n_acc3, 64);
        }
        if (st.block_untimed > 0) {
            st.block_untimed--;           // the passes right after a switch pay for the other shape's graph
        } else if (slot.spec_len_t > 0) {
            const double ms = (t - slot.spec_len_t) / 1e3;
            if (ms < 1000.0) {
                mean(st.ms[arm], ms, st.n_ms[arm], 64);
            }
        }
        slot.spec_len_t = t;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.clear();
                } else {
                    SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        splice_own_tokens(slot, task);

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            if (slot.tts.ctx.set_input(task.tts_inp.get()) != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }

            // strixllama: speculative sampling, with a sampler whose distribution it can compute (temperature above 0,
            // no mirostat, the chain ending in dist); greedy decoding keeps the exact match
            {
                static const bool on = !getenv("STRIX_SPEC_SAMPLING") || atoi(getenv("STRIX_SPEC_SAMPLING")) != 0;
                static const float qscale = getenv("STRIX_SPEC_QSCALE") ? (float) atof(getenv("STRIX_SPEC_QSCALE")) : 1.0f;

                slot.spec_sampling = on && spec && common_speculative_get_synth_probs(spec.get()).empty() &&
                    common_sampler_spec_supported(slot.smpl.get());
                SLT_DBG(slot, "speculative sampling %s (chain: %s)\n", slot.spec_sampling ? "on" : "off",
                        common_sampler_print(slot.smpl.get()).c_str());
                if (slot.spec_sampling) {
                    const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                        ? std::random_device{}()
                        : task.params.sampling.seed;
                    slot.spec_draft_rng.seed(seed ^ 0x9e3779b9u);
                    slot.spec_verify_rng.seed(seed ^ 0x85ebca6bu);

                    const auto & sp = task.params.sampling;
                    slot.spec_sample.temp   = sp.temp;
                    slot.spec_sample.top_k  = sp.top_k;
                    slot.spec_sample.top_p  = sp.top_p;
                    slot.spec_sample.min_p  = sp.min_p;
                    slot.spec_sample.qscale = qscale;
                }
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()));
            if (!slot.audio_stream) {
                send_error(slot, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx,
                              const std::vector<float> * logits = nullptr) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = logits ? get_token_probabilities(logits->data(), (int) logits->size(), n_probs_request)
                                                       : get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (!decision.labels.empty()) {
            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_batch);
            if (logits == nullptr) {
                send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                return;
            }
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            for (const llama_token label : decision.labels) {
                GGML_ASSERT(label >= 0 && label < n_vocab);
                res->scores.push_back(logits[label]);
            }
            if (!decision.label_groups.empty()) {
                std::vector<float> scores;
                size_t i = 0;
                for (const int32_t n : decision.label_groups) {
                    GGML_ASSERT(n > 0 && i + n <= res->scores.size());
                    scores.push_back(*std::max_element(res->scores.begin() + i, res->scores.begin() + i + n));
                    i += n;
                }
                res->scores = std::move(scores);
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): the scores are the first rows
            for (int32_t i = 0; i < decision.n_scores; i++) {
                const float * embd = i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
        }

        std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            return a->t_last_used < b->t_last_used;
        });

        free_slots.resize(std::min(free_slots.size(), n_slots_needed));

        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // strixllama: how far a turn start must be from the last checkpoint to get one of its own. At least
    // --checkpoint-min-step, and a quarter of the way to the end of the prompt: dense near the end, where edits and
    // regenerations land, sparse far back (a 100K prompt of short turns gets ~10)
    int64_t anchor_spacing(int64_t pos, int64_t n_prompt) const {
        return std::max<int64_t>(params_base.checkpoint_min_step, (n_prompt - pos) / 4);
    }

    // strixllama: a prompt is cut only where a real turn begins - its last user message, when no checkpoint stands there
    // yet (an edit of the message forks there). What comes before is one piece of context: its turn starts used to be
    // anchors with a batch cut at each (the first user message, then the spaced ones), ~11 short ubatches on a 156K
    // conversation read fresh, 3% of its prefill. Checkpoints there now come where a batch ends anyway, spaced as the
    // anchors were, for an edit further back or a conversation forking inside the prefix. STRIX_CKPT_ANCHORS=1 brings
    // the cuts back (0.3.2-0.4.7)
    static bool ckpt_anchors() {
        static const bool on = getenv("STRIX_CKPT_ANCHORS") && atoi(getenv("STRIX_CKPT_ANCHORS")) != 0;
        return on;
    }

    // strixllama: checkpoints at an answer's edges instead of prompt batches cut short near their end (STRIX_CKPT_EDGES=0:
    // the cuts at the end offsets and at the last user message, as up to 0.3.1). A regenerate, a client that drops the
    // reasoning or re-renders a tool call, an answer cut by Stop: the next prompt forks at or inside the last answer,
    // and the state where it started - the prompt's end, taken as the first token is sampled - serves them all. An edit
    // of the new message forks where the answer before it ended: the slot's state as the continuing request arrives.
    // Both are taken where the state already stands, so neither adds a pass.
    static bool ckpt_edges() {
        static const bool on = !getenv("STRIX_CKPT_EDGES") || atoi(getenv("STRIX_CKPT_EDGES")) != 0;
        return on;
    }

    bool ckpt_wanted(const server_slot & slot) const {
        return ckpt_edges() && params_base.n_ctx_checkpoints > 0 && slot.task && slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
            (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0) &&
            !slot.prompt.tokens.empty() && slot.prompt.tokens[slot.prompt.tokens.size() - 1] != LLAMA_TOKEN_NULL;
    }

    // strixllama: the tokens end in "<think>\n" - a thinking prompt. A client that drops the reasoning sends that answer
    // back as "<think>\n\n</think>...", and "\n\n" is a single token, so the next prompt forks one token before this one
    // ends: the checkpoint where the answer starts is taken there, one token early, by processing the last token alone.
    // A regenerate then processes that token again for its logits.
    bool think_tail(const server_tokens & toks, int64_t n) const {
        if (!ckpt_edges() || n < 2) {
            return false;
        }
        const llama_token last = toks[n - 1];
        const llama_token prev = toks[n - 2];
        return last != LLAMA_TOKEN_NULL && prev != LLAMA_TOKEN_NULL &&
            common_token_to_piece(ctx_tgt, last, true) == "\n" && common_token_to_piece(ctx_tgt, prev, true) == "<think>";
    }

    // a checkpoint within `d` tokens before `pos`
    static bool has_ckpt_near(const server_slot & slot, int64_t pos, int64_t d) {
        for (const auto & c : slot.prompt.checkpoints) {
            if (c.n_tokens <= pos && c.n_tokens >= pos - d) {
                return true;
            }
        }
        return false;
    }

    // a checkpoint of the slot's state as it stands, whose memory must end where its tokens do; a failure costs a replay
    // later, not the request
    bool checkpoint_here(server_slot & slot) {
        auto * mem = llama_get_memory(ctx_tgt);
        const llama_pos pos_min = llama_memory_seq_pos_min(mem, slot.id);
        const llama_pos pos_max = llama_memory_seq_pos_max(mem, slot.id);
        if (pos_min < 0 || pos_max + 1 != slot.prompt.tokens.pos_next()) {
            return false;
        }
        try {
            create_checkpoint(slot, 0, pos_min, pos_max);
        } catch (const std::exception & e) {
            SLT_WRN(slot, "no checkpoint at %d tokens: %s\n", slot.prompt.n_tokens(), e.what());
            return false;
        }
        return true;
    }

    // strixllama: a regenerate restored from the checkpoint where the answer started: its first token is sampled from the
    // logits kept there, as post_decode samples a finished prompt's
    void sample_regenerated(server_slot & slot, const std::vector<float> & logits) {
        slot.stats.n_gen = 0;
        slot.i_batch     = -1;
        slot.init_sampler();

        slot.state        = SLOT_STATE_GENERATING;
        slot.n_prompt_end = slot.prompt.n_tokens();

        if (slot.can_speculate()) {
            common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
        }

        llama_token id;
        {
            scoped_timer timer(t_sampl, n_sampl);
            id = common_sampler_sample_logits(slot.smpl.get(), logits.data(), (int) logits.size());
        }

        common_sampler_accept(slot.smpl.get(), id, true);

        const int64_t t_now = ggml_time_us();

        slot.stats.n_gen += 1;
        slot.stats.update_prompt_last();
        slot.t_print_last = t_now;
        slot.n_gen_last = 0;
        slot.stats.update_gen_last();

        const bool special = params_base.special ||
            slot.task->params.sampling.preserved_tokens.find(id) != slot.task->params.sampling.preserved_tokens.end();

        completion_token_output result;
        result.tok          = id;
        result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, special);
        result.prob         = 1.0f;

        if (slot.task->params.sampling.n_probs > 0) {
            populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, -1, &logits);
        }

        SLT_INF(slot, "regenerate: the answer is sampled again where it started, %d tokens, nothing processed\n", slot.prompt.n_tokens());

        if (!process_token(result, slot)) {
            slot.print_timings();
            send_final_response(slot);
            slot.release();
            return;
        }

        slot.print_timings_tg();
    }

    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        strixllama_fault("ckpt");
        const int id_task = slot.task->id;

        // strixllama: which checkpoint goes when the list is full. The earliest stays: it is where the system prompt
        // ends (the first user message), which every conversation that starts with it comes back to. Of the others,
        // this task's stay if they can, and the one to go is the one whose loss costs least: a rewind into the
        // stretch it starts replays from the checkpoint before it instead, and rewinds land near the end more often
        // than far back - so its value is (gap before) x (gap after) / (distance from the end). Upstream erased
        // every other task's checkpoint within min-step of the previous one, which left the first and this task's
        // only, and a second conversation with the same 10K system prompt went back to the first checkpoint
        auto & ckpts = slot.prompt.checkpoints;
        // strixllama: nor does the one where this task's last user message starts, which an edit of the message forks
        // from: next to the prompt's end, whose checkpoint is taken as the first token is sampled, it was the cheapest
        // to lose by that measure and went first on any prompt long enough to fill the list (here and for the budget)
        const int64_t n_last_user = slot.task->params.message_spans.last_user_message_pos();
        auto last_user_ckpt = [&](const common_prompt_checkpoint & c) {
            return n_last_user >= 0 && c.n_tokens <= n_last_user && c.n_tokens >= n_last_user - 16;
        };
        while (!ckpts.empty() && ckpts.size() >= (size_t) params_base.n_ctx_checkpoints) {
            ckpts.sort([](const common_prompt_checkpoint & a, const common_prompt_checkpoint & b) {
                return a.n_tokens < b.n_tokens;
            });
            std::vector<std::list<common_prompt_checkpoint>::iterator> at;
            for (auto it = ckpts.begin(); it != ckpts.end(); ++it) {
                at.push_back(it);
            }
            const int64_t n_end = slot.prompt.n_tokens();
            size_t victim = at.size();
            for (int pass = 0; pass < 2 && victim == at.size(); ++pass) {
                double v_min = 0.0;
                for (size_t i = 1; i < at.size(); ++i) {
                    if (pass == 0 && at[i]->id_task == id_task) {
                        continue;
                    }
                    if (last_user_ckpt(*at[i])) {
                        continue;
                    }
                    const int64_t n_i  = at[i]->n_tokens;
                    const int64_t prev = at[i - 1]->n_tokens;
                    const int64_t next = i + 1 < at.size() ? at[i + 1]->n_tokens : std::max<int64_t>(n_end, n_i);
                    const double v = double(n_i - prev + 1) * double(next - n_i + 1) / double(std::max<int64_t>(n_end - n_i, 0) + 4096);
                    if (victim == at.size() || v < v_min) {
                        v_min  = v;
                        victim = i;
                    }
                }
            }
            if (victim == at.size()) {
                victim = 0;                            // a list of one
            }
            SLT_INF(slot, "erasing context checkpoint at n_tokens = %" PRId64 " (%zu of %zu, size = %.3f MiB)\n",
                    at[victim]->n_tokens, victim + 1, at.size(), (float) at[victim]->size() / 1024 / 1024);
            ckpts.erase(at[victim]);
        }

        // strixllama: the checkpoints of every slot share one budget in RAM (STRIX_CKPT_BUDGET, 24 by default, ~2.7 GB at
        // ~113 MiB each; 0: only each slot's n_ctx_checkpoints). Eight conversations of three turns held 6.5 GB of them, and
        // more with every turn. Over the budget, the slot holding the most in RAM (of equals the least recently used) gives
        // one up: its least valuable by the measure above, never its first (the end of the system prompt), this task's last.
        // So one busy conversation still keeps n_ctx_checkpoints, and eight keep three each. Checkpoints the disk tier holds
        // for an idle slot (no bytes here) do not count.
        {
            static const int budget = getenv("STRIX_CKPT_BUDGET") ? atoi(getenv("STRIX_CKPT_BUDGET")) : 24;
            while (budget > 0) {
                int           total  = 0;
                server_slot * most   = nullptr;
                size_t        most_n = 0;
                for (auto & s : slots) {
                    size_t n = 0;
                    for (const auto & c : s.prompt.checkpoints) {
                        n += !c.data_tgt.empty();
                    }
                    total += (int) n;
                    if (n >= 2 && (n > most_n || (n == most_n && most != nullptr && s.t_last_used < most->t_last_used))) {
                        most   = &s;
                        most_n = n;
                    }
                }
                if (total + 1 <= budget || most == nullptr) {
                    break;
                }
                auto & cl = most->prompt.checkpoints;
                cl.sort([](const common_prompt_checkpoint & a, const common_prompt_checkpoint & b) {
                    return a.n_tokens < b.n_tokens;
                });
                std::vector<std::list<common_prompt_checkpoint>::iterator> at;
                for (auto it = cl.begin(); it != cl.end(); ++it) {
                    at.push_back(it);
                }
                const int64_t n_end  = most->prompt.n_tokens();
                size_t        victim = at.size();
                for (int pass = 0; pass < 2 && victim == at.size(); ++pass) {
                    double v_min = 0.0;
                    for (size_t i = 1; i < at.size(); ++i) {
                        if (at[i]->data_tgt.empty() || (pass == 0 && most == &slot && at[i]->id_task == id_task) ||
                                (most == &slot && last_user_ckpt(*at[i]))) {
                            continue;
                        }
                        const int64_t n_i  = at[i]->n_tokens;
                        const int64_t prev = at[i - 1]->n_tokens;
                        const int64_t next = i + 1 < at.size() ? at[i + 1]->n_tokens : std::max<int64_t>(n_end, n_i);
                        const double v = double(n_i - prev + 1) * double(next - n_i + 1) / double(std::max<int64_t>(n_end - n_i, 0) + 4096);
                        if (victim == at.size() || v < v_min) {
                            v_min  = v;
                            victim = i;
                        }
                    }
                }
                if (victim == at.size()) {
                    break;
                }
                SLT_INF(*most, "erasing context checkpoint at n_tokens = %" PRId64 " for the RAM budget (%d in RAM across the slots, budget %d)\n",
                        at[victim]->n_tokens, total, budget);
                cl.erase(at[victim]);
            }
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if (it->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", it->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto & cur = slot.prompt.checkpoints.emplace_back();

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        const int64_t t_ck0 = ggml_time_us();
        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const int64_t t_ck1 = ggml_time_us();
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (getenv("STRIX_CKPT_TIMING")) {
            SLT_INF(slot, "checkpoint at %" PRId64 ": target %.1f ms (%.1f MiB), draft %.1f ms (%.1f MiB)\n", cur.n_tokens,
                    (t_ck1 - t_ck0) / 1000.0, cur.data_tgt.size() / 1048576.0, (ggml_time_us() - t_ck1) / 1000.0, cur.data_dft.size() / 1048576.0);
        }
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    static bool ckpt_read_buf(std::ifstream & ifs, std::vector<uint8_t> & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    static void ckpt_write_buf(std::ofstream & ofs, const std::vector<uint8_t> & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & cur : slot.prompt.checkpoints) {
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<common_prompt_checkpoint> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            common_prompt_checkpoint cur;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(cur));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back().data_dft.empty()) {
            const bool ok = checkpoints.back().load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur.clear_dft();
                }
            }
        }
        slot.prompt.checkpoints = std::move(checkpoints);
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(std::filesystem::u8path(filepath), std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // strixllama: whether it waits for room in the pool is decided afresh below (pool_guard_on)
                    task.wait_pool = false;

                    // strixllama: another slot is computing this prompt's prefix right now: wait for it
                    if (wait_for_prefix(task)) {
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    pool_deferred = false;
                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // strixllama: no room in the unified pool for it yet: it waits, holding no slot, until there is
                        // (the deferred tasks in update_slots)
                        if (pool_deferred) {
                            task.wait_pool = true;
                            if (task.wait_pool_t0 == 0) {
                                task.wait_pool_t0 = ggml_time_us();
                                SRV_INF("task %d waits for room in the KV pool: %zu prompt tokens, %u cells, %" PRId64 " free\n",
                                        id_task, task.tokens.size(), llama_n_ctx(ctx_tgt), pool_free());
                            }
                        }
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.wait_pool_t0 != 0) {
                        SRV_INF("task %d starts after %.1f s waiting for room in the KV pool\n", id_task, (ggml_time_us() - task.wait_pool_t0) / 1e6);
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (params_base.cache_idle_slots) {
                        for (auto & slot : slots) {
                            if (!slot.is_processing()) {
                                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                                if (slot.prompt_save(*prompt_cache)) {
                                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                                    prompt_cache->update();
                                }

                                if (params_base.kv_unified) {
                                    // [TAG_IDLE_SLOT_CLEAR]
                                    slot.prompt_clear();
                                }
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    bool found = false;
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            found = true;
                            break;
                        }
                    }
                    // strixllama (issue #28): not in a slot - it may have been deferred after the cancel was posted
                    if (!found) {
                        queue_tasks.cancel_pending(task.id_target);
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;
                    res->n_tasks_deferred = (int) queue_tasks.queue_tasks_deferred_size();

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                        common_speculative_set_state(spec.get(), slot->id, {});   // a slot file has no drafter state
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_DISK_PERSIST:
                {
                    // strixllama: the server is about to be stopped, and every conversation in a slot leaves memory
                    // with it - each goes to the disk tier as it would on leaving its slot (its last run, the
                    // recurrent state at its end, its last prompt's checkpoints), and the answer waits for the
                    // writer. A slot still generating is left alone: its request is about to be cut off anyway.
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;
                    const int64_t t0 = ggml_time_us();
                    int n_saved = 0;
                    int64_t n_tokens = 0;
                    if (prompt_cache && prompt_cache->has_disk()) {
                        for (auto & slot : slots) {
                            if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                                continue;
                            }
                            if (slot.prompt_save(*prompt_cache, /* ram = */ false, /* wait = */ true)) {
                                n_saved++;
                                n_tokens += slot.prompt.n_tokens();
                            }
                        }
                        res->success = prompt_cache->disk_drain(120000);
                    } else {
                        res->success = true;
                    }
                    res->message = string_format("%d conversations, %lld tokens, %.0f ms%s", n_saved, (long long) n_tokens,
                                                 (ggml_time_us() - t0) / 1000.0, res->success ? "" : "; the writer did not finish in time");
                    SRV_INF("persist: %s\n", res->message.c_str());
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    // strixllama: a slot that threw part way through its turn - adding to the batch, or changing its cache; an
    // exhausted commit limit throws std::bad_alloc from anywhere that allocates. Its tokens no longer say what its
    // memory holds, and a conversation that went on from there fed the recurrent state positions it had seen already,
    // or skipped some (GitHub issue #1); with one slot, its tokens left in a batch no slot owned aborted the server.
    // Its tokens leave the batch if that is still being built, and its conversation leaves the cache: the next
    // request for it is processed again, or read back from the disk tier.
    void slot_failed(server_slot & slot, const std::string & what) {
        SLT_ERR(slot, "got exception: %s\n", what.c_str());
        send_error(slot, std::string("got exception: ") + what, ERROR_TYPE_SERVER);
        slot.release();
        if (!batch.decoding) {
            batch.drop_slot(slot.id);
            if (batch.slot_batched == &slot) {
                batch.slot_batched = batch.size() > 0 ? get_slot_by_id(batch.tokens[0].id_slot) : nullptr;
            }
        }
        slot.prompt_clear();
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(slot);
            } catch (const std::exception & e) {
                slot_failed(slot, e.what());
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                slot_failed(*slot, e.what());
            }
        }
    }

    // strixllama: as for one slot that failed, every slot that was in the batch loses its conversation - how much of
    // the batch reached its memory is not known (the decode error path below does the same)
    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);
        if (n > 0) {
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
        if (strixllama_spec_timing::enabled()) {
            const int64_t now = ggml_time_us();
            if (g_spec_timing.t_exit) { g_spec_timing.gap += now - g_spec_timing.t_exit; }
            g_spec_timing.t_enter = now;
        }
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // strixllama: disk tier version 3 - a conversation's full runs go to the store as it grows, each written once;
        // gathering one takes ~15 ms, once every disk_run positions
        if (prompt_cache && prompt_cache->has_disk()) {
            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    slot.persist_runs(*prompt_cache, /* leaving = */ false, /* wait = */ false);
                }
            }
        }

        // strixllama: prompts waiting for another slot's prefix (wait_for_prefix) go back to the queue once that slot
        // is past it, has left that prompt, or two minutes went by; prompts waiting for room in the pool once they fit
        // (pool_guard_on) - one that has waited a minute holds back those behind it, so it is not passed for ever
        {
            const int64_t now = ggml_time_us();
            bool pool_blocked = false;
            queue_tasks.pop_deferred_if([&](const server_task & t) {
                if (t.wait_pool) {
                    if (pool_blocked) {
                        return false;
                    }
                    const bool fits = !pool_any_busy() || pool_fits((int64_t) t.tokens.size() + pool_answer_room(task_n_predict(t)));
                    pool_blocked = !fits && now - t.wait_pool_t0 > 60 * 1000 * 1000;
                    return fits;
                }
                if (t.wait_slot < 0 || t.wait_slot >= (int) slots.size()) {
                    return false;
                }
                const auto & s = slots[t.wait_slot];
                return (s.state != SLOT_STATE_STARTED && s.state != SLOT_STATE_PROCESSING_PROMPT) ||
                       (int64_t) s.prompt.n_tokens() > t.wait_n || now - t.wait_t0 > 120 * 1000 * 1000;
            });
        }

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                // strixllama: nothing is running, so this is when conversations go to disk - in blocks, once one
                // has grown by disk_block tokens since it was last written
                persist_idle_slots();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        // strixllama (issue #28): a slot that stays busy while nothing runs - no step takes anything, it does not wait for
        // room in the pool, for audio or for a parent that runs - is what GET /slots reports as is_processing after the
        // log went quiet. Said once, with its state, after 10 s
        {
            // a child of an n_cmpl > 1 request waits for its parent's prompt. A parent that left its slot (an error, a
            // cancel of its own id) never wakes it, and the child stayed busy for good. Parent and children are put in
            // their slots together, and the children leave this state before the parent can finish: a child whose
            // parent task is in no busy slot has nothing left to wait for. It adds no rows, so the batch is untouched
            for (auto & s : slots) {
                if (s.state != SLOT_STATE_WAIT_OTHER || !s.task) {
                    continue;
                }
                const int id_parent = s.task->id_parent;
                const bool has_parent = std::any_of(slots.begin(), slots.end(), [&](const server_slot & p) {
                    return p.is_processing() && p.task && p.task->id == id_parent;
                });
                if (!has_parent) {
                    SLT_WRN(s, "its parent task %d is gone, released\n", id_parent);
                    send_error(s, "the request this completion was part of ended", ERROR_TYPE_SERVER);
                    s.release();
                }
            }
            const auto stuck = [&](const server_slot & s) {
                if (!s.is_processing() || s.audio_wait || s.pool_waiting || s.pool_paused || !s.task ||
                        s.task->type == SERVER_TASK_TYPE_TTS) {
                    return false;
                }
                if (s.state == SLOT_STATE_WAIT_OTHER) {
                    for (const auto & p : slots) {
                        if (p.is_processing() && p.task && p.task->id == s.task->id_parent) {
                            return false;              // its parent is there, and runs
                        }
                    }
                }
                return true;
            };
            const bool any = batch.size() == 0 && std::any_of(slots.begin(), slots.end(), stuck);
            const int64_t now = ggml_time_us();
            if (!any) {
                t_busy_empty_us   = 0;
                busy_empty_warned = false;
            } else if (t_busy_empty_us == 0) {
                t_busy_empty_us = now;
            } else if (!busy_empty_warned && now - t_busy_empty_us > 10 * 1000 * 1000) {
                busy_empty_warned = true;
                static const char * names[] = { "idle", "wait_other", "started", "processing_prompt", "done_prompt", "generating" };
                for (const auto & s : slots) {
                    if (stuck(s)) {
                        SLT_WRN(s, "busy (state %s, %d of %d prompt tokens, %d generated) but nothing of it has run for %.0f s\n",
                                names[(int) s.state], s.prompt.n_tokens(), s.task->n_tokens(), (int) s.stats.n_gen,
                                (now - t_busy_empty_us) / 1e6);
                    }
                }
            }
        }

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        if (spec && spec_adapt_on()) {
            spec_adapt.t_pure = spec_adapt.t_gen_rows > 0 && batch.size() == spec_adapt.t_gen_rows;
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        batch.decoding = true;
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                const int64_t t_pd0 = strixllama_spec_timing::enabled() ? ggml_time_us() : 0;
                post_decode(n_tokens, off);
                if (t_pd0) { g_spec_timing.post += ggml_time_us() - t_pd0; }
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
        if (spec && spec_adapt_on()) {
            spec_adapt_done();
        }
        if (strixllama_spec_timing::enabled()) { g_spec_timing.t_exit = ggml_time_us(); }
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.n_predict_max > 0 ? slot.n_predict_max : 512;
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        if (spec && spec_adapt_on()) {
            spec_adapt_tick();
        }

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && slot.task->type == SERVER_TASK_TYPE_TTS) {
                // TTS slots drive their own decode loop in process_tts_slots(), never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // strixllama: a draft pays for itself on one conversation, not on several at once. Every drafted token is
        // verified, and in this mixture of experts each verified token reads the weights of ~10 more experts;
        // several conversations already share the trunk's cost, so their drafts add verification they cannot
        // win back. STRIX_SPEC_DRAFT_BY_SLOTS caps the draft by how many slots generate this step: "3,2,2,0"
        // drafts 3 tokens for one, 2 for two or three and none from four on.
        // A request that samples (speculative sampling, see spec_sampling) has its drafts accepted less often than a
        // greedy one - at temperature 0.7 on prose ~67% at the first position against ~86% - so a draft position pays
        // for itself less often: STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED is its table, also with one slot (unset: as greedy).
        int n_draft_cap         = INT_MAX;
        int n_draft_cap_sampled = INT_MAX;
        int n_gen               = 0;
        if (spec) {
            auto table = [](const char * name) {
                std::vector<int> v;
                const char * e = getenv(name);
                for (const char * p = e; p && *p; ) {
                    v.push_back(std::max(0, atoi(p)));
                    p = strchr(p, ',');
                    p = p ? p + 1 : nullptr;
                }
                return v;
            };
            static const std::vector<int> by_slots         = table("STRIX_SPEC_DRAFT_BY_SLOTS");
            static const std::vector<int> by_slots_sampled = table("STRIX_SPEC_DRAFT_BY_SLOTS_SAMPLED");
            for (const auto & s : slots) {
                n_gen += s.state == SLOT_STATE_GENERATING;
            }
            if (n_gen > 0 && !by_slots.empty()) {
                n_draft_cap = by_slots[std::min<size_t>(n_gen, by_slots.size()) - 1];
            }
            n_draft_cap_sampled = n_gen > 0 && !by_slots_sampled.empty()
                ? by_slots_sampled[std::min<size_t>(n_gen, by_slots_sampled.size()) - 1]
                : n_draft_cap;
            const int user_cap = g_strix_draft_cap.load(std::memory_order_relaxed);
            n_draft_cap         = std::min(n_draft_cap, user_cap);
            n_draft_cap_sampled = std::min(n_draft_cap_sampled, user_cap);
            if (n_gen >= 2 && spec_adapt_on()) {
                const int d_max = std::min(common_speculative_n_max(spec.get()), user_cap);
                n_draft_cap = n_draft_cap_sampled = spec_adapt_choose(n_gen, d_max, std::min(n_draft_cap, d_max));
            }
        }
        const int n_draft_limit = spec ? std::min(common_speculative_n_max(spec.get()), g_strix_draft_cap.load(std::memory_order_relaxed)) : 0;

        // strixllama: the cells this step's answers take so far (see pool_guard_on)
        int64_t n_pool_step = 0;
        const int64_t n_spec_max = spec ? std::min<int64_t>(n_draft_limit, std::max(n_draft_cap, n_draft_cap_sampled + 1)) : 0;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS) {
                return;
            }

            // strixllama: no cells for this answer's next tokens: idle conversations go to disk, and failing that it
            // waits a step for another conversation to finish (see pool_guard_on)
            if (pool_guard_on() && params_base.kv_unified) {
                const int64_t need = 1 + std::max<int64_t>(n_spec_max, (int64_t) slot.spec_draft.size());
                while (pool_free() - n_pool_step < need + POOL_STEP_MARGIN && try_clear_idle_slots()) {
                }
                if (pool_free() - n_pool_step < need + POOL_STEP_MARGIN) {
                    if (!slot.pool_paused) {
                        SLT_WRN(slot, "the KV pool (%u cells) is full: the answer waits for another conversation to finish\n", llama_n_ctx(ctx_tgt));
                    }
                    slot.pool_paused = true;
                    return;
                }
                slot.pool_paused = false;
                n_pool_step += need;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int cap = slot.spec_sampling ? n_draft_cap_sampled : n_draft_cap;
                slot.spec_len_arm = -1;
                if (slot.spec_sampling && n_gen == 1 && cap >= 2 && cap < n_draft_limit && cap < slot.get_n_draft_max() &&
                        spec_len_on()) {
                    slot.spec_len_arm = choose_spec_len(slot);
                    cap += slot.spec_len_arm;
                    slot.spec_len_used[slot.spec_len_arm]++;
                }
                const int n_draft_max = std::min(slot.get_n_draft_max(), cap);

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject && !slot.spec_sampling ? &slot.spec_draft_q : nullptr,   // strixllama: ours records q itself
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };

                        slot.spec_draft_q.clear();
                        if (slot.spec_sampling) {
                            slot.spec_sample.rng = &slot.spec_draft_rng;
                            slot.spec_sample.q   = &slot.spec_draft_q;
                            common_speculative_get_draft_params(spec.get(), slot.id).sample = &slot.spec_sample;
                        }

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // strixllama: STRIX_SPEC_TIMING=1 without drafts (MTP off) - the step begins here all the same
        if (drafting.empty() && strixllama_spec_timing::enabled()) {
            g_spec_timing.pre += ggml_time_us() - g_spec_timing.t_enter;
            g_spec_timing.begin_pass();
        }

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            const bool st = strixllama_spec_timing::enabled();
            if (st) { g_spec_timing.pre += ggml_time_us() - g_spec_timing.t_enter; g_spec_timing.begin_pass(); }
            const int64_t t0 = st ? ggml_time_us() : 0;
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
            if (st) { g_spec_timing.draft += ggml_time_us() - t0; }
        }

        // strixllama: the drafter makes the drafts of one step the same length (STRIX_SPEC_EVEN_DRAFTS); a generating slot
        // that drafted nothing this step (its cap ran out, it cannot speculate) would still make the verify batch
        // uneven, and the hybrid memory would run it as several passes of the whole model. Every draft is cut to the
        // shortest, unless a slot replays tokens it has already accepted.
        if (spec && generating.size() > 1) {
            static const bool even = !getenv("STRIX_SPEC_EVEN_DRAFTS") || atoi(getenv("STRIX_SPEC_EVEN_DRAFTS")) != 0;
            bool replay = false;
            size_t len = SIZE_MAX;
            for (const server_slot * s : generating) {
                replay = replay || s->spec_is_replay;
                len = std::min(len, s->spec_draft.size());
            }
            if (even && !replay) {
                for (server_slot * s : generating) {
                    if (s->spec_draft.size() > len) {
                        s->spec_draft.resize(len);
                    }
                }
            }
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    ckpt.data_spec.clear();
                    common_speculative_get_state(spec.get(), slot.id, ckpt.data_spec);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });
        if (spec && spec_adapt_on()) {
            spec_adapt.t_gen_rows = batch.size();
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        // strixllama: while conversations generate, a step takes at most STRIX_PREFILL_BUDGET prompt tokens (default
        // 2048, 0: up to n_batch), so their next tokens wait for that much of another conversation's prefill rather
        // than for n_batch tokens of it; the ragged ubatch runs their tokens in the same pass. Six agents on eight
        // slots (tmp/ragged/agent_sim.py): no stall over 2.8 s instead of up to 4.9 s, time to first token as without
        // it; 1024 kept every stall under 2 s but cost 20-30% of the time to first token
        int32_t n_batch_prompt = n_batch;
        {
            static const int32_t budget = [] {
                const char * e = getenv("STRIX_PREFILL_BUDGET");
                return e ? atoi(e) : 2048;
            }();
            if (budget > 0 && batch.size() > 0) {
                n_batch_prompt = std::min<int32_t>(n_batch, batch.size() + budget);
            }
        }
        // strixllama: the prompt tokens a step takes, which the next step's per-layer-embedding pregather expects
        const int32_t n_prompt_step = std::max<int32_t>(1, n_batch_prompt - batch.size());

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            // strixllama: prompts in the order their requests arrived (task ids grow with arrival), not by slot number:
            // the request that came first gets its tokens into a step first (STRIX_PROMPT_ORDER=slot: by slot)
            static const bool by_arrival = !getenv("STRIX_PROMPT_ORDER") || std::string(getenv("STRIX_PROMPT_ORDER")) != "slot";
            std::vector<server_slot *> prompt_order;
            prompt_order.reserve(slots.size());
            for (auto & s : slots) {
                prompt_order.push_back(&s);
            }
            if (by_arrival) {
                std::stable_sort(prompt_order.begin(), prompt_order.end(), [](const server_slot * a, const server_slot * b) {
                    return (a->task ? a->task->id : INT_MAX) < (b->task ? b->task->id : INT_MAX);
                });
            }

            iterate(prompt_order, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch_prompt) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // strixllama: a regenerate restored where its answer started: the logits it is sampled from
                    std::vector<float> regen_logits;

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // STRIX_STATE_HASH: what the slot holds as a task starts - the recurrent part and the whole
                        // state - to tell a restored conversation from a resident one (debugging only)
                        if (getenv("STRIX_STATE_HASH") && slot.prompt.n_tokens() > 0) {
                            for (const llama_state_seq_flags fl : { (llama_state_seq_flags) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, (llama_state_seq_flags) 0 }) {
                                std::vector<uint8_t> st(llama_state_seq_get_size_ext(ctx_tgt, slot.id, fl));
                                llama_state_seq_get_data_ext(ctx_tgt, st.data(), st.size(), slot.id, fl);
                                SLT_INF(slot, "STATE_HASH %s: %zu bytes, %016llx (%d tokens)\n", fl ? "recurrent" : "whole", st.size(),
                                        (unsigned long long) XXH3_64bits(st.data(), st.size()), slot.prompt.n_tokens());
                                // DEV: STRIX_STATE_DUMP=<dir> writes the whole state as the task starts, to diff two runs
                                if (!fl && getenv("STRIX_STATE_DUMP")) {
                                    const std::string fn = std::string(getenv("STRIX_STATE_DUMP")) + "/state_" +
                                        std::to_string(slot.prompt.n_tokens()) + "_" + std::to_string(slot.task->id) + ".bin";
                                    if (FILE * f = fopen(fn.c_str(), "wb")) {
                                        fwrite(st.data(), 1, st.size(), f);
                                        fclose(f);
                                    }
                                }
                            }
                        }

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt)) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            // strixllama: how the client treats an answer. A request that goes past the last prompt's end and
                            // keeps less than the answer re-rendered it (dropped the reasoning, re-serialized a tool call,
                            // cut it); one that keeps it all continued it as generated; one that forks before the prompt's
                            // end is another branch - nothing learnt. A regenerate (nothing new) says nothing either
                            // A conversation loaded back from the store comes only as far as this prompt shares it, so its
                            // answer is often not in the slot: then the prompt is compared with the answer's first tokens as
                            // they were generated (tail_known)
                            if (slot.n_prompt_end > 0 && n_past < slot.task->n_tokens()) {
                                if (slot.prompt.n_tokens() > slot.n_prompt_end) {
                                    slot.tail_forks = n_past >= slot.n_prompt_end && n_past < slot.prompt.n_tokens();
                                } else if (slot.tail_n > 0 && slot.task->tokens.get_text_tokens().size() == slot.task->tokens.size() &&
                                        (int64_t) slot.task->n_tokens() >= slot.n_prompt_end + slot.tail_n) {
                                    slot.tail_forks = tail_hash(slot.task->tokens.get_text_tokens(), slot.n_prompt_end, slot.tail_n) != slot.tail_hash_v;
                                }
                            }
                            slot.tail_n      = 0;
                            slot.tail_hash_v = 0;

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
                            // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
                            const llama_pos pos_eval = pos_next - (has_new_tokens ? 0 : 1);

                            // a state or a checkpoint is useful when its pos_min is below this threshold
                            const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                // strixllama: a regenerate - the prompt is the cache's up to where its last answer started,
                                // and the checkpoint taken there kept the logits the answer's first token came from: the
                                // state goes back there and the token is sampled from them, nothing is processed
                                if (ckpt_edges() && !has_new_tokens && pos_min >= pos_min_thold && !slot.task->is_parent() &&
                                        lora_get_enabled_ids(slot.lora).empty()) {
                                    for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                                        if (it->n_tokens != n_past || it->logits.empty() || it->pos_max + 1 != pos_next) {
                                            continue;
                                        }
                                        if (it->data_tgt.empty() && !(prompt_cache && prompt_cache->ckpt_page_in(slot.prompt.tokens, slot.ckpt_paged, *it))) {
                                            break;
                                        }
                                        it->load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        it->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        common_speculative_set_state(spec.get(), slot.id, it->data_spec);
                                        regen_logits = it->logits;
                                        break;
                                    }
                                }

                                if (regen_logits.empty() && pos_min >= pos_min_thold) {
                                    // search for a context checkpoint
                                    auto usable = [&](const auto & cur) {
                                        // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                        SLT_TRC(slot, "checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
                                        // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
                                        if (cur.pos_max > pos_next) {
                                            return false;
                                        }
                                        return cur.pos_min < pos_min_thold || cur.pos_min == 0;
                                    };
                                    auto it = std::find_if(slot.prompt.checkpoints.rbegin(), slot.prompt.checkpoints.rend(), usable);

                                    bool do_reset = it == slot.prompt.checkpoints.rend();

                                    // strixllama: an idle slot hands its checkpoints' bytes back to the disk tier; the one
                                    // a rewind picks is read back now. One that cannot be is dropped and the next older one
                                    // tried: replaying from an earlier checkpoint still beats processing the whole prompt.
                                    while (!do_reset && it->data_tgt.empty()) {
                                        const int64_t t_in = ggml_time_us();
                                        if (prompt_cache && prompt_cache->ckpt_page_in(slot.prompt.tokens, slot.ckpt_paged, *it)) {
                                            SLT_INF(slot, "read checkpoint at %" PRId64 " tokens back from the disk tier in %.0f ms\n",
                                                    it->n_tokens, (ggml_time_us() - t_in) / 1000.0);
                                            break;
                                        }
                                        SLT_WRN(slot, "checkpoint at %" PRId64 " tokens could not be read back from the disk tier, trying an older one\n", it->n_tokens);
                                        slot.prompt.checkpoints.erase(std::next(it).base());
                                        it = std::find_if(slot.prompt.checkpoints.rbegin(), slot.prompt.checkpoints.rend(), usable);
                                        do_reset = it == slot.prompt.checkpoints.rend();
                                    }

                                    if (!do_reset) {
                                        // restore the context checkpoint
                                        const int64_t t_ld0 = ggml_time_us();
                                        if (!it->load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                            !it->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                            if (it->id_task != -1) {
                                                GGML_ABORT("failed to restore context checkpoint\n");
                                            }
                                            // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                            SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                            do_reset = true;
                                        } else if (getenv("STRIX_CKPT_TIMING")) {
                                            SLT_INF(slot, "checkpoint at %" PRId64 " restored in %.1f ms\n", it->n_tokens, (ggml_time_us() - t_ld0) / 1000.0);
                                        }
                                    }

                                    if (!do_reset) {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, it->data_spec);

                                        pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                                        n_past   = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) it->n_tokens);
                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) it->size() / 1024 / 1024);
                                    }

                                    if (do_reset) {
                                        SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                        pos_next = 0;
                                        n_past = 0;
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // strixllama: the request continues the whole cache - the answer before it came back as it was
                        // generated. The state now, at that answer's end, is where an edit of the new message goes back to
                        if (regen_logits.empty() && n_past > 0 && n_past == slot.prompt.n_tokens() && n_past < slot.task->n_tokens() &&
                                ckpt_wanted(slot) && !has_ckpt_near(slot, n_past, 0)) {
                            checkpoint_here(slot);
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (regen_logits.empty() && n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.size() + slot.task->n_tokens() > n_batch) {
                            return;
                        }
                    }

                    // strixllama: the prompt's next piece only as far as there are cells for it, a few left to each answer
                    // being generated; an image goes whole. Idle conversations go to disk to make room, and otherwise the
                    // prompt waits for another conversation to finish (see pool_guard_on)
                    int32_t n_batch_slot = n_batch_prompt;
                    if (pool_guard_on() && params_base.kv_unified && slot.prompt.n_tokens() < slot.task->n_tokens()) {
                        slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);   // what the cache held past the prompt

                        int64_t n_media = 0;
                        for (size_t i = slot.prompt.n_tokens(); i < (size_t) slot.task->n_tokens() && input_tokens[i] == LLAMA_TOKEN_NULL; ) {
                            const size_t n = mtmd_input_chunk_get_n_tokens(input_tokens.find_chunk(i).get());
                            n_media += (int64_t) n;
                            i += std::max<size_t>(n, 1);
                        }
                        const int64_t n_text = std::min<int64_t>(slot.task->n_tokens() - slot.prompt.n_tokens() - n_media, n_batch_prompt - batch.size());
                        const int64_t n_want = n_media + std::max<int64_t>(n_text, 0);
                        const int64_t n_min  = n_media + (n_text > 0 ? 1 : 0);

                        auto keep_for_answers = [&]() {
                            int64_t n = POOL_STEP_MARGIN;
                            for (const auto & s : slots) {
                                n += s.state == SLOT_STATE_GENERATING ? POOL_ANSWER_KEEP : 0;
                            }
                            return n;
                        };
                        int64_t room = pool_free() - keep_for_answers();
                        if (room < n_want) {
                            make_room(slot, (size_t) (slot.prompt.n_tokens() + n_want + keep_for_answers()));
                            room = pool_free() - keep_for_answers();
                        }
                        if (room < n_min || room <= 0) {
                            if (!slot.pool_waiting) {
                                SLT_WRN(slot, "the KV pool (%u cells) is full: the prompt waits for another conversation to finish (%d of %d tokens in)\n",
                                        llama_n_ctx(ctx_tgt), slot.prompt.n_tokens(), slot.task->n_tokens());
                            }
                            slot.pool_waiting = true;
                            return;
                        }
                        slot.pool_waiting = false;
                        n_batch_slot = (int32_t) std::min<int64_t>(n_batch_prompt, batch.size() + room - n_media);
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    // strixllama: the slot's tokens and its memory must agree before anything is added - the memory holds
                    // positions up to p0 - 1 and the recurrent state is at p0 - 1 (for a hybrid memory the lowest position
                    // is the recurrent one, the highest the lower of the two). If they do not, going on feeds the
                    // recurrent state positions it has seen already, or skips some (GitHub issue #1): the conversation
                    // is processed again from its start instead. Not checked with images in the prompt, whose
                    // positions run ahead of their cells - but checked with a vision projector loaded and none in it.
                    if (slot.prompt.tokens.get_text_tokens().size() == slot.prompt.tokens.size()) {
                        auto * mem_tgt = llama_get_memory(ctx_tgt);
                        const llama_pos pos_max = llama_memory_seq_pos_max(mem_tgt, slot.id);
                        const llama_pos pos_min = llama_memory_seq_pos_min(mem_tgt, slot.id);
                        if (pos_max != p0 - 1 || pos_min > p0 - 1) {
                            SLT_WRN(slot, "the cache is out of step with its tokens: %d tokens, but the memory holds positions [%d, %d]; "
                                    "processing the prompt from its start\n", slot.prompt.n_tokens(), pos_min, pos_max);
                            slot.prompt_clear();
                        }
                    }

                    // strixllama: a regenerate restored where its answer started (above): sampled, nothing to process
                    if (!regen_logits.empty() && slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        sample_regenerated(slot, regen_logits);
                        return;
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    // strixllama: anchors (STRIX_CKPT_ANCHORS, see ckpt_anchors), the points a later prompt forks from.
                    // The first user message is where the system prompt ends, which every conversation that starts with
                    // it comes back to; the other turn starts get a checkpoint when far enough from the last one, the
                    // spacing shrinking towards the end of the prompt, where edits and regenerations land (see
                    // anchor_spacing)
                    const auto first_user_pos = spans.first_user_message_pos();
                    const int64_t n_prompt_all = slot.task->n_tokens();
                    // strixllama: the last user message starts right after the checkpoint where the answer before it
                    // ended (a continuing request takes one): no cut there (see ckpt_edges)
                    const bool last_user_covered = ckpt_edges() && last_user_pos >= 0 && has_ckpt_near(slot, last_user_pos, 16);
                    const bool think_end = think_tail(input_tokens, n_prompt_all);
                    // the checkpoint n_ubatch before the end is upstream's cover for an edit near the end of a long
                    // last message; the last message's own start covers it when that is within the same distance
                    const bool ubatch_offset = !(last_user_pos >= 0 && n_prompt_all - last_user_pos <= 4 + (int64_t) n_ubatch);
                    // the checkpoint the anchors below are spaced from: the latest, or this batch's own start when that
                    // gets one - it is made only once the batch is filled, and spacing from the older one cut a short
                    // batch at the next turn start that then got no checkpoint
                    const int64_t batch_start = slot.prompt.n_tokens();
                    int64_t ckpt_ref = slot.prompt.checkpoints.empty() ? -1 : slot.prompt.checkpoints.back().n_tokens;
                    if (do_checkpoint && batch_start > 0) {
                        const bool start_anchor = spans.is_turn_start(batch_start) && ((batch_start == last_user_pos && !last_user_covered) ||
                                (ckpt_anchors() && (batch_start == first_user_pos || ckpt_ref < 0 ||
                                batch_start >= ckpt_ref + anchor_spacing(batch_start, n_prompt_all))));
                        const bool start_offset = (!ckpt_edges() && (batch_start == n_prompt_all - std::min<int64_t>(n_batch, 4) ||
                                (ubatch_offset && batch_start == n_prompt_all - std::min<int64_t>(n_batch, 4 + n_ubatch)))) ||
                                (think_end && batch_start == n_prompt_all - 1);
                        if (start_anchor || start_offset) {
                            ckpt_ref = batch_start;
                        }
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch_slot) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        if (!slot.task->decision.order.empty()) {
                            batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                        }
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message (see ckpt_anchors); with the anchors, also at the first one
                        // and at the other turn starts far enough from the last checkpoint
                        if (do_checkpoint && spans.is_turn_start(slot.prompt.n_tokens())) {
                            const int64_t pos = slot.prompt.n_tokens();

                            if ((pos == last_user_pos && !last_user_covered) || (ckpt_anchors() && (pos == first_user_pos ||
                                    ckpt_ref < 0 || pos >= ckpt_ref + anchor_spacing(pos, n_prompt_all)))) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint && think_end && slot.task->n_tokens() == slot.prompt.n_tokens() + 1) {
                            break;
                        }
                        if (do_checkpoint && !ckpt_edges()) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                if (offset != 4 && !ubatch_offset) {
                                    continue;
                                }
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // strixllama: while this batch is on the GPU, gather what the next one needs from disk - the
                    // model's per-layer-embedding rows, ~0.2-0.7 s a batch otherwise spent before its compute. The
                    // n-gram lookups reach back two tokens, so those come along as context. The next chunk is as long
                    // as this step's: n_batch alone, the prefill budget while others generate (it then follows their
                    // tokens in the batch, which the reader allows for). Chunks under 4096 tokens used to gather for
                    // themselves - every 2048-token chunk beside generating conversations, the last chunk of a prompt.
                    // This chunk's own rows, when the step before did not announce them (a prompt's first chunk): read
                    // now, on a thread of their own, so the reads overlap the rest of the step's preparation and the
                    // graph build; the batch's gather waits for them
                    {
                        const int64_t cur_end = slot.prompt.n_tokens();
                        const int64_t cur_beg = cur_end - (int64_t) (batch.size() - n_tokens_prev);
                        if (cur_end - cur_beg >= 64 && cur_beg != slot.ple_announced) {
                            const int64_t beg = std::max<int64_t>(0, cur_beg - 2);
                            std::vector<llama_token> toks;
                            toks.reserve(cur_end - beg);
                            bool media = false;
                            for (int64_t i = beg; i < cur_end && !media; ++i) {
                                const llama_token t = input_tokens[i];
                                media = t == LLAMA_TOKEN_NULL;
                                toks.push_back(t);
                            }
                            if (!media) {
                                llama_strix_pregather_now(ctx_tgt, toks.data(), (int32_t) toks.size(), (int32_t) (cur_beg - beg));
                            }
                        }
                        slot.ple_announced = -1;
                    }
                    if (slot.prompt.n_tokens() < slot.task->n_tokens()) {
                        const int64_t nxt = slot.prompt.n_tokens();
                        const int64_t end = std::min<int64_t>(slot.task->n_tokens(), nxt + n_prompt_step);
                        const int64_t beg = std::max<int64_t>(0, nxt - 2);
                        if (end - nxt >= 64) {
                            std::vector<llama_token> toks;
                            toks.reserve(end - beg);
                            bool media = false;
                            for (int64_t i = beg; i < end && !media; ++i) {
                                const llama_token t = input_tokens[i];
                                media = t == LLAMA_TOKEN_NULL;
                                if (!media) {
                                    toks.push_back(t);
                                }
                            }
                            if (!media) {                   // a batch with an image in it gathers for itself
                                llama_strix_prefetch(ctx_tgt, toks.data(), (int32_t) toks.size(), (int32_t) (nxt - beg));
                                slot.ple_announced = nxt;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_turn_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;
                    // strixllama: the batch starts at the last user message the loop cut it at, or where the batch
                    // before it ended, spaced from the last checkpoint as the anchors were (see ckpt_anchors; with them,
                    // at an anchor), or at one of the offsets before the end
                    const bool spaced = slot.prompt.checkpoints.empty() ||
                            n_tokens_start >= slot.prompt.checkpoints.back().n_tokens + anchor_spacing(n_tokens_start, n_prompt_all);
                    const bool is_anchor = (is_user_start && is_last_user_message && !last_user_covered) || (ckpt_anchors() ?
                            is_user_start && (n_tokens_start == first_user_pos || spaced) : n_tokens_start > 0 && spaced);
                    const bool is_end_offset = (!ckpt_edges() && (n_tokens_start == n_prompt_all - std::min<int64_t>(n_batch, 4) ||
                            (ubatch_offset && n_tokens_start == n_prompt_all - std::min<int64_t>(n_batch, 4 + n_ubatch)))) ||
                            (think_end && n_tokens_start == n_prompt_all - 1);

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end && !is_anchor) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // strixllama: at the anchors and the offsets before the end only - not at every batch that starts
                    // within n_ubatch of the end, and not at turn starts closer to the last checkpoint than the spacing
                    do_checkpoint = do_checkpoint && (is_anchor || is_end_offset ||
                            (slot.prompt.checkpoints.empty() && near_prompt_end));
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }

        // strixllama: nothing went into the step, three times in a row, because every busy conversation waits for cells
        // (see pool_guard_on): the one that arrived last gives way - a prompt that holds cells, with an error a client
        // may retry, else an answer, by ending as if its context were full. Its conversation stays in the slot, to go to
        // disk or be purged like any idle one as the others need the room
        if (pool_guard_on() && params_base.kv_unified) {
            const bool stalled = batch.size() == 0 && std::any_of(slots.begin(), slots.end(), [](const server_slot & s) {
                return s.is_processing() && (s.pool_waiting || s.pool_paused);
            });
            n_pool_stalls = stalled ? n_pool_stalls + 1 : 0;
            if (n_pool_stalls >= 3) {
                n_pool_stalls = 0;
                auto last_of = [&](const std::function<bool(const server_slot &)> & which) {
                    server_slot * last = nullptr;
                    for (auto & s : slots) {
                        if (s.is_processing() && which(s) && (!last || s.task->id > last->task->id)) {
                            last = &s;
                        }
                    }
                    return last;
                };
                server_slot * prompt = last_of([](const server_slot & s) { return s.pool_waiting && s.prompt.n_tokens() > 0; });
                server_slot * answer = prompt ? nullptr : last_of([](const server_slot & s) { return s.pool_paused; });
                if (prompt == nullptr && answer == nullptr) {
                    prompt = last_of([](const server_slot & s) { return s.pool_waiting; });
                }
                if (prompt != nullptr) {
                    SLT_WRN(*prompt, "the KV pool (%u cells) is full and every busy conversation waits for room: this request gives way\n", llama_n_ctx(ctx_tgt));
                    send_error(*prompt, "The KV cache is full with other conversations; try again shortly.", ERROR_TYPE_UNAVAILABLE);
                    prompt->release();
                } else if (answer != nullptr) {
                    SLT_WRN(*answer, "the KV pool (%u cells) is full and every busy conversation waits for room: this answer ends here\n", llama_n_ctx(ctx_tgt));
                    answer->truncated      = true;
                    answer->stop           = STOP_TYPE_LIMIT;
                    answer->has_next_token = false;
                    answer->print_timings();
                    send_final_response(*answer);
                    answer->release();
                }
            }
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                if (!slot.task->decision.order.empty()) {
                    batch.set_decision_order(batch.size() - 1, slot.task->decision.order[cur_token_idx]);
                }
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        const bool st = strixllama_spec_timing::enabled();
        const int64_t t_dec0 = st ? ggml_time_us() : 0;
        queue_tasks.yield_to_queue([&]() {
            strixllama_fault("decode");
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });
        if (st) { g_spec_timing.decode += ggml_time_us() - t_dec0; g_spec_timing.n_batch_tokens += batch.view.size(); }

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            const int64_t t_proc0 = st ? ggml_time_us() : 0;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });
            if (st) { g_spec_timing.process += ggml_time_us() - t_proc0; }

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        strixllama_fault("post");
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // strixllama: the generating slots of a step are sampled at once, one thread each (STRIX_PARALLEL_SAMPLING, on by
        // default; 0: one after the other). A slot's sampler, its candidates and its random state are its own, and the
        // logits are only read once the context has synchronized, so each slot samples the token it did before; what
        // follows - accepting it, the text, the stop checks, the responses - still runs slot by slot in order. With eight
        // conversations this was ~1.6 ms of every step, the GPU idle. A row the exact fast top-k takes (~60 us) is sampled
        // in turn below: the threads of an eight-row step cost more than its rows (1.08 -> 0.58 ms)
        std::vector<llama_token> pre_sampled(slots.size(), LLAMA_TOKEN_NULL);
        const int64_t t_ps0 = strixllama_spec_timing::enabled() ? ggml_time_us() : 0;
        {
            // 2: also sample each slot again the old way from a copy of its sampler, taken first, and stop on a difference
            static const int mode = getenv("STRIX_PARALLEL_SAMPLING") ? atoi(getenv("STRIX_PARALLEL_SAMPLING")) : 1;
            const bool on = mode != 0;
            std::vector<size_t> work;
            if (on) {
                for (size_t k = 0; k < slots.size(); ++k) {
                    const server_slot & slot = slots[k];
                    if (slot.state == SLOT_STATE_GENERATING && is_inside_view(slot.i_batch) && slot.task &&
                            !(slot.can_speculate() && !slot.spec_draft.empty()) && !slot.task->params.sampling.backend_sampling &&
                            !common_sampler_fast_applies(slot.smpl.get())) {
                        work.push_back(k);
                    }
                }
            }
            if (work.size() >= 2) {
                llama_synchronize(ctx_tgt);
                const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
                std::vector<const float *> rows(work.size());
                for (size_t w = 0; w < work.size(); ++w) {
                    rows[w] = llama_get_logits_ith(slots[work[w]].ctx_tgt, slots[work[w]].i_batch - off);
                }
                bool ok = true;
                for (const float * r : rows) {
                    ok = ok && r != nullptr;
                }
                std::vector<common_sampler *> copies;
                if (ok && mode == 2) {
                    for (const size_t k : work) {
                        copies.push_back(common_sampler_clone(slots[k].smpl.get()));
                    }
                }
                if (ok) {
                    scoped_timer timer(t_sampl, n_sampl);
                    std::vector<std::thread> threads;
                    threads.reserve(work.size() - 1);
                    std::vector<std::exception_ptr> errors(work.size());
                    auto run = [&](size_t w) {
                        try {
                            pre_sampled[work[w]] = common_sampler_sample_logits(slots[work[w]].smpl.get(), rows[w], n_vocab);
                        } catch (...) {
                            errors[w] = std::current_exception();
                        }
                    };
                    for (size_t w = 1; w < work.size(); ++w) {
                        threads.emplace_back(run, w);
                    }
                    run(0);
                    for (auto & t : threads) {
                        t.join();
                    }
                    // a slot whose sampling threw samples again the usual way below, where the error reaches iterate()
                    for (size_t w = 0; w < work.size(); ++w) {
                        if (errors[w]) {
                            pre_sampled[work[w]] = LLAMA_TOKEN_NULL;
                        }
                    }
                }
                if (!copies.empty()) {
                    static int64_t n_checked = 0;
                    for (size_t w = 0; w < work.size(); ++w) {
                        const server_slot & slot = slots[work[w]];
                        const llama_token old_way = common_sampler_sample(copies[w], slot.ctx_tgt, slot.i_batch - off);
                        common_sampler_free(copies[w]);
                        if (pre_sampled[work[w]] != LLAMA_TOKEN_NULL && old_way != pre_sampled[work[w]]) {
                            SRV_ERR("parallel sampling check: slot %d sampled %d, the old way %d\n", slot.id, pre_sampled[work[w]], old_way);
                            GGML_ABORT("parallel sampling check failed");
                        }
                        ++n_checked;
                    }
                    if (n_checked % 512 < work.size()) {
                        SRV_WRN("parallel sampling check: %lld tokens, the same as sampled one by one\n", (long long) n_checked);
                    }
                }
            }
        }

        if (t_ps0) { g_spec_timing.sample += ggml_time_us() - t_ps0; }

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }

                // strixllama: where the answer starts - the prompt's end, the drafter caught up on it - with the logits the
                // first token is sampled from next, for a regenerate (see ckpt_edges)
                const bool think = think_tail(slot.prompt.tokens, slot.prompt.n_tokens());
                slot.n_prompt_end = slot.prompt.n_tokens() - (think ? 1 : 0);
                if (ckpt_wanted(slot) && !think && checkpoint_here(slot)) {
                    const float * lg = llama_get_logits_ith(ctx_tgt, slot.i_batch - off);
                    if (lg != nullptr) {
                        slot.prompt.checkpoints.back().logits.assign(lg, lg + llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt))));
                    }
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id = pre_sampled[&slot - slots.data()];
            if (id == LLAMA_TOKEN_NULL) {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            if (glim_trace) {
                if (slot.stats.n_gen == 0) {
                    std::string line = "GD prompt";
                    for (auto t : slot.prompt.tokens.get_text_tokens()) {
                        line += " " + std::to_string(t);
                    }
                    fprintf(stderr, "%s\n", line.c_str());
                }
                glim_row(slot.ctx_tgt, tok_idx, slot.stats.n_gen, 0, 1, -1, id);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());
                const int64_t t_smp0 = strixllama_spec_timing::enabled() ? ggml_time_us() : 0;
                // strixllama: a draft drawn from q (every token with its q) is verified by speculative sampling, as is a
                // replay of one; a draft without q (another drafter's) by an exact match. Upstream's rejection sampling
                // (use_spec_rejection) where ours is not on
                const bool use_spec = synth_probs.empty() && slot.spec_sampling &&
                    (slot.spec_is_replay || slot.spec_draft_q.size() >= slot.spec_draft.size());

                // drafters that fill no distribution fall back here
                const bool use_rejection = !slot.spec_sampling && slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (use_spec) {
                    accepted = common_sampler_sample_and_accept_n_spec(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            slot.spec_draft_q, slot.spec_verify_rng, slot.spec_is_replay);
                } else if (!slot.spec_sampling && slot.spec_is_replay && slot.use_spec_rejection()) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }
                if (t_smp0) { g_spec_timing.sample += ggml_time_us() - t_smp0; }

                GGML_ASSERT(accepted.size() >= 1);

                // strixllama: a turn that ends at an accepted draft token (the end of turn drafted with what follows it,
                // a newline, the next turn's start) drops the tokens after it as a rejected draft. Kept, they went into
                // the slot's cache and memory, past the end of the answer, and the next request of the conversation -
                // the answer, the end of turn, the next message - parted from the slot before the state it held: the
                // whole answer was processed again from its checkpoint (326 of 810 tokens for a third chat turn)
                for (size_t i = 0; i + 1 < accepted.size(); ++i) {
                    if (llama_vocab_is_eog(vocab, accepted[i])) {
                        accepted.resize(i + 1);
                        break;
                    }
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_rollback > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }
                        common_speculative_set_state(spec.get(), slot.id, ckpt.data_spec);

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                if (glim_trace) {
                    for (size_t i = 0; i <= n_draft; ++i) {
                        glim_row(slot.ctx_tgt, spec_i_batch[i], slot.stats.n_gen, i, n_draft + 1,
                                i < n_draft ? slot.spec_draft[i] : -1, i < accepted.size() ? accepted[i] : -1);
                    }
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            if (!slot.spec_is_replay) {
                note_spec_len(slot, n_accepted);
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
            if (glim_trace) {
                fprintf(stderr, "GD keep %d %zu %d %d\n", (int) slot.stats.n_gen, ids.size(),
                        (int) slot.prompt.tokens.pos_next(), (int) llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mctx != nullptr && mtmd_support_audio_stream(impl->mctx),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    // strixllama: STRIX_REQUEST_LOG - the request as received and what the server derived from it, written with each
    // task's result (server-queue.cpp); the rendered prompt is left out, it is the messages again
    if (server_request_log_on()) {
        rd.log_body   = req.body;
        rd.log_server = data;
        if (rd.log_server.is_object()) {
            rd.log_server.erase("prompt");
        }
    }

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;
            if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && data.contains("strix_resp_tools") &&
                    data.at("strix_resp_tools").is_object() && !data.at("strix_resp_tools").empty()) {
                task.params.resp_tools = std::make_shared<const json>(data.at("strix_resp_tools"));
            }

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// strixllama: POST /strix/spec {"draft_max": n} - the draft length from the next step on, no reload (see g_strix_draft_cap)
static std::unique_ptr<server_res_generator> strix_spec_response(std::unique_ptr<server_res_generator> res, const server_http_req & req) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception &) {
        body = json::object();
    }
    if (!body.is_object() || !body.contains("draft_max") || !body.at("draft_max").is_number_integer()) {
        res->error(format_error_response("draft_max (an integer) is required", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    const int n = std::max(0, body.at("draft_max").get<int>());
    g_strix_draft_cap.store(n, std::memory_order_relaxed);
    SRV_INF("draft length set to %d\n", n);
    res->ok({ { "draft_max", n } });
    return res;
}

// strixllama: POST /strix/persist - see SERVER_TASK_TYPE_DISK_PERSIST
static std::unique_ptr<server_res_generator> strix_persist_response(std::unique_ptr<server_res_generator> res, const server_http_req & req) {
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_DISK_PERSIST);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    }
    auto result = rd.next(req.should_stop);
    if (!result) {
        GGML_ASSERT(req.should_stop());
        return res;
    }
    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }
    res->ok(result->to_json());
    return res;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        // strixllama: the requests waiting in the queue, beside the slots (the app's Logs page)
        res->headers["X-Strix-Waiting"] = std::to_string(res_task->n_tasks_deferred);
        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        // strixllama: tools the model was not offered are named in a response header, so a client can tell
        const json unsupported = json_value(body, "strix_resp_unsupported", json::array());
        body.erase("strix_resp_unsupported");
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        auto res_impl = handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
        if (unsupported.is_array() && !unsupported.empty()) {
            std::string names;
            for (const auto & n : unsupported) {
                names += (names.empty() ? "" : ", ") + (n.is_string() ? n.get<std::string>() : n.dump());
            }
            res_impl->headers["X-Rulith-Unsupported-Tools"] = names;
        }
        return res_impl;
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req &, server_http_context::ws_conn & conn) {
        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", mtmd_get_audio_sample_rate(ctx_server.mctx)}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto res = create_response();
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // the current item is the committed one, its transcript completes it and the next item opens
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        auto res = create_response();
        res->set_req(&req); // will also set spipe if needed

        if (!ctx_server.has_cap_tts()) {
            res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

        json body = json::parse(req.body);

        // multipart form fields arrive as strings, correct the types of the numeric and boolean params
        for (const char * k : { "top_k", "n_predict", "max_tokens", "seed" }) {
            if (body.contains(k) && body[k].is_string()) {
                body[k] = std::stoll(body[k].get<std::string>());
            }
        }
        for (const char * k : { "top_p", "repeat_penalty" }) {
            if (body.contains(k) && body[k].is_string()) {
                body[k] = std::stof(body[k].get<std::string>());
            }
        }
        if (body.contains("stream") && body["stream"].is_string()) {
            body["stream"] = body["stream"] == "true";
        }

        std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
        if (prompt.empty()) {
            res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const std::string response_format = json_value(body, "response_format", std::string("wav"));

        server_task task(SERVER_TASK_TYPE_TTS);
        server_schema::eval_tts_schema(params, task, body);
        const bool stream = task.params.stream;
        task.tts_inp.set_prompt(prompt);
        task.tts_inp.set_lang(json_value(body, "lang", std::string()));
        task.tts_inp.data.stream    = stream;
        task.tts_inp.data.out_type  = response_format == "pcm"
            ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
            : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
        // note: -1 is clamped to 0 by the sampler, it will disable the penalty
        task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
        task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
        if (task.tts_inp.data.top_k > 0) {
            task.params.sampling.top_k = task.tts_inp.data.top_k;
        }
        if (task.tts_inp.data.top_p > 0) {
            task.params.sampling.top_p = task.tts_inp.data.top_p;
        }

        // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
        const unsigned char * speaker_ref_data = nullptr;
        size_t speaker_ref_len  = 0;
        std::string speaker_ref_b64_decoded;

        auto speaker_ref_file = req.files.find("speaker_ref");
        if (speaker_ref_file != req.files.end()) {
            speaker_ref_data = speaker_ref_file->second.data.data();
            speaker_ref_len  = speaker_ref_file->second.data.size();
        } else {
            std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
            if (!speaker_ref_b64.empty()) {
                try {
                    speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
                } catch (const std::exception &) {
                    res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
                speaker_ref_len  = speaker_ref_b64_decoded.size();
            }
        }

        if (speaker_ref_len > 0) {
            auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
            if (!wrapper.bitmap) {
                res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
        } else {
            SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
        }

        auto & rd = res->rd;
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));

        // raw float32 LE mono samples; audio/L16 would imply 16-bit big-endian (RFC 2586)
        const std::string content_type = response_format == "pcm"
            ? "audio/pcm;rate=" + std::to_string(info.sample_rate) + ";encoding=float;bits=32"
            : "audio/wav";

        if (!stream) {
            auto result = rd.next(req.should_stop);
            if (!result) {
                GGML_ASSERT(req.should_stop());
                return res; // connection is closed
            }
            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            res->status       = 200;
            res->content_type = content_type;
            res->data         = std::move(tts_res->audio);
            return res;
        } else {
            auto first_result = rd.next(req.should_stop);
            if (!first_result) {
                GGML_ASSERT(req.should_stop());
                return res; // connection is closed
            }
            if (first_result->is_error()) {
                res->error(first_result->to_json());
                return res;
            }
            auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
            GGML_ASSERT(first_tts_res != nullptr);

            res->status       = 200;
            res->content_type = content_type;
            res->data          = std::move(first_tts_res->audio);
            bool is_done       = first_tts_res->final;

            res->set_next([res_this = res.get(), is_done](std::string & output) mutable -> bool {
                // flush buffered audio before is_done - the first result can already be final
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                if (is_done) {
                    return false;
                }
                if (res_this->should_stop()) {
                    return false;
                }

                server_response_reader & rd = res_this->rd;
                if (!rd.has_next()) {
                    return false;
                }
                auto result = rd.next([&res_this]() { return res_this->should_stop(); });
                if (!result || result->is_error()) {
                    return false;
                }
                auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
                GGML_ASSERT(tts_res != nullptr);
                output  = std::move(tts_res->audio);
                is_done = tts_res->final;
                return true;
            });
        }

        return res;
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (decision.is_joint()) {
                // one result with the scores of all the questions, in order
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[0].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                i_score += question.options.size();
                n_tokens = result->n_tokens;
            }
            for (size_t variant = 0; !decision.is_joint() && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_strix_persist = [this](const server_http_req & req) {
        return strix_persist_response(create_response(), req);
    };

    this->post_strix_spec = [this](const server_http_req & req) {
        return strix_spec_response(create_response(), req);
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
