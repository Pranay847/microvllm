#include "microvllm/sequence_state.hpp"

#include <algorithm>
#include <utility>

namespace microvllm {
namespace {

// Earliest index at which any (non-empty) stop string occurs in `text`, or npos.
std::size_t earliest_stop(const std::string& text, const std::vector<std::string>& stops) {
    std::size_t best = std::string::npos;
    for (const std::string& s : stops) {
        if (s.empty()) {
            continue;
        }
        best = std::min(best, text.find(s));
    }
    return best;
}

// Longest stop string. A stop of length L can only begin L-1 bytes before the current
// end, so withholding (max_stop - 1) trailing bytes guarantees nothing is ever emitted
// into a region that later turns out to be inside a stop string.
std::size_t max_stop_len(const std::vector<std::string>& stops) {
    std::size_t m = 0;
    for (const std::string& s : stops) {
        m = std::max(m, s.size());
    }
    return m;
}

// Largest n' <= n such that text[0, n') does not end partway through a UTF-8 character.
// Engines may return a multi-byte character split across several token pieces; emitting
// a delta that ends mid-character would hand the sink (and the JSON encoder behind
// /generate/stream) bytes that are not valid UTF-8 on their own. Invalid sequences are
// passed through unchanged -- holding them back would never complete them.
std::size_t utf8_boundary(const std::string& text, std::size_t n) {
    std::size_t i    = n;
    std::size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(text[i - 1]) & 0xC0U) == 0x80U) {
        --i;
        ++cont;
    }
    if (i == 0) {
        return n;
    }
    const auto        lead = static_cast<unsigned char>(text[i - 1]);
    const std::size_t len  = (lead & 0xE0U) == 0xC0U   ? 2
                             : (lead & 0xF0U) == 0xE0U ? 3
                             : (lead & 0xF8U) == 0xF0U ? 4
                                                       : 1;
    return (len > 1 && cont + 1 < len) ? i - 1 : n;
}

}  // namespace

SequenceState::SequenceState(SeqId seq, RequestSpec spec, ITokenSink& sink,
                             std::vector<Token> prompt)
    : seq_(seq),
      spec_(std::move(spec)),
      sink_(sink),
      prompt_(std::move(prompt)),
      holdback_(max_stop_len(spec_.stop)) {
    usage_.prompt_tokens = static_cast<std::uint32_t>(prompt_.size());
}

Pos SequenceState::feed_pos() const {
    // completion_tokens is incremented as each token is accepted, so by the time this is
    // read for the pending token it already counts it: k-th token -> n_prompt + k - 1.
    return static_cast<Pos>(prompt_.size()) + static_cast<Pos>(usage_.completion_tokens) - 1;
}

void SequenceState::adopt_cached_prefix(std::size_t n_tokens) {
    // Never adopt the entire prompt: the final prefill chunk is what samples the first
    // token, so at least one token must still go through the engine.
    const std::size_t take = std::min(n_tokens, prompt_.empty() ? 0 : prompt_.size() - 1);
    prefilled_                   = take;
    usage_.cached_prompt_tokens  = static_cast<std::uint32_t>(take);
}

std::size_t SequenceState::prefill_remaining() const {
    return prompt_.size() - prefilled_;
}

BatchItem SequenceState::take_prefill_chunk(std::size_t budget) {
    const std::size_t take = std::min(budget, prefill_remaining());
    const std::size_t from = prefilled_;
    prefilled_ += take;

    // Only the chunk that completes the prompt asks the engine for a token; earlier
    // chunks exist purely to populate this sequence's KV cache.
    return BatchItem{
        .seq    = seq_,
        .tokens = std::span<const Token>(prompt_).subspan(from, take),
        .pos0   = static_cast<Pos>(from),
        .sample = prefill_remaining() == 0,
    };
}

BatchItem SequenceState::decode_item() const {
    return BatchItem{
        .seq = seq_, .tokens = std::span<const Token>(&pending_, 1), .pos0 = feed_pos(),
        .sample = true};
}

std::size_t SequenceState::safe_prefix() const {
    std::size_t n = text_.size();
    if (holdback_ != 0) {
        n = n >= holdback_ - 1 ? n - (holdback_ - 1) : 0;
    }
    return utf8_boundary(text_, n);
}

void SequenceState::flush_upto(std::size_t upto) {
    if (upto > emitted_) {
        sink_.on_text(std::string_view(text_).substr(emitted_, upto - emitted_));
        emitted_ = upto;
    }
}

void SequenceState::stop_with(FinishReason reason) {
    reason_   = reason;
    finished_ = true;
}

bool SequenceState::accept(IModelEngine& engine, const GenStep& step) {
    if (finished_) {
        return false;
    }
    if (step.is_eog) {
        stop_with(FinishReason::kEos);
        return false;
    }
    if (usage_.completion_tokens >= spec_.max_tokens) {
        stop_with(FinishReason::kMaxTokens);
        return false;
    }

    text_ += engine.piece(step.token);
    ++usage_.completion_tokens;

    const std::size_t stop_at = earliest_stop(text_, spec_.stop);
    if (stop_at != std::string::npos) {
        flush_upto(stop_at);  // emit up to the stop, never into or past it
        stop_with(FinishReason::kStopString);
        return false;
    }

    flush_upto(safe_prefix());

    if (sink_.cancelled()) {
        flush_upto(text_.size());
        stop_with(FinishReason::kCancelled);
        return false;
    }

    pending_ = step.token;
    return true;
}

void SequenceState::fail(std::string message, FinishReason reason) {
    error_ = std::move(message);
    stop_with(reason);
}

void SequenceState::finish() {
    if (notified_) {
        return;  // idempotent: an unwinding scheduler must not double-notify
    }
    notified_ = true;
    finished_ = true;

    if (reason_ == FinishReason::kError || reason_ == FinishReason::kContextOverflow) {
        sink_.on_error(error_);
        return;
    }
    // A clean finish flushes the held-back tail; a stop-string finish must not, since
    // that tail is exactly the text that must be suppressed.
    if (reason_ == FinishReason::kEos || reason_ == FinishReason::kMaxTokens) {
        flush_upto(text_.size());
    }
    sink_.on_finish(reason_, usage_);
}

}  // namespace microvllm
