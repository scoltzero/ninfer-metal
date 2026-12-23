#pragma once

#include "forward_plan.h"
#include "omlx_m5/types.h"

#include <deque>
#include <memory>
#include <unordered_map>

namespace omlx::m5::detail {

struct RequestPenaltyToken {
  std::uint32_t token = 0;
  float repetition = 1.0F;
  float presence = 0.0F;
  float frequency = 0.0F;
};
static_assert(sizeof(RequestPenaltyToken) == 16);

// A request owns its history. Verification uses a copy advanced through only
// the draft prefix preceding each row and never commits a rejected suffix.
class RequestControlState {
public:
  RequestControlState(const SubmitRequest &request, std::uint32_t vocabulary)
      : sampling_(&request.sampling),
        budget_(request.thinking_budget ? &*request.thinking_budget : nullptr),
        grammar_(request.grammar_constraint.get()),
        has_repetition_(request.sampling.repetition_penalty != 1.0F),
        has_presence_or_freq_(request.sampling.presence_penalty != 0.0F ||
                              request.sampling.frequency_penalty != 0.0F),
        rep_window_(has_repetition_
                        ? std::size_t(request.sampling.repetition_context_size)
                        : 0U),
        thinking_open_(budget_ && budget_->start_in_thinking),
        owns_grammar_commit_(true) {
    if (budget_) {
      const auto valid = [vocabulary](const auto &ids) {
        return std::all_of(ids.begin(), ids.end(), [vocabulary](auto id) {
          return id >= 0 && std::uint32_t(id) < vocabulary;
        });
      };
      if (!valid(budget_->start_token_ids) || !valid(budget_->end_token_ids) ||
          !valid(budget_->force_token_ids)) {
        throw std::invalid_argument("thinking_budget token outside model vocabulary");
      }
      marker_width_ = std::max(budget_->start_token_ids.size(),
                               budget_->end_token_ids.size());
    }
    if (rep_window_ != 0U) {
      const auto size = request.prompt_tokens.size();
      const auto initial = std::min(size, rep_window_);
      for (auto i = size - initial; i < size; ++i)
        history_.push_back(std::uint32_t(request.prompt_tokens[i]));
    }
    if (has_presence_or_freq_) {
      committed_gen_counts_ =
          std::make_shared<std::unordered_map<std::uint32_t, std::uint32_t>>();
    }
  }

  // Copies are used for speculative lookahead trials (`auto trial = *controls_`)
  // and must never commit tentative draft tokens to `grammar_`.
  RequestControlState(const RequestControlState &other)
      : sampling_(other.sampling_),
        budget_(other.budget_),
        grammar_(other.grammar_),
        has_repetition_(other.has_repetition_),
        has_presence_or_freq_(other.has_presence_or_freq_),
        rep_window_(other.rep_window_),
        marker_width_(other.marker_width_),
        forced_index_(other.forced_index_),
        thinking_open_(other.thinking_open_),
        owns_grammar_commit_(false),
        thinking_count_(other.thinking_count_),
        history_(other.history_),
        committed_gen_counts_(other.committed_gen_counts_),
        trial_gen_counts_(other.trial_gen_counts_),
        recent_(other.recent_) {}

  RequestControlState &operator=(const RequestControlState &other) {
    if (this != &other) {
      sampling_ = other.sampling_;
      budget_ = other.budget_;
      grammar_ = other.grammar_;
      has_repetition_ = other.has_repetition_;
      has_presence_or_freq_ = other.has_presence_or_freq_;
      rep_window_ = other.rep_window_;
      marker_width_ = other.marker_width_;
      forced_index_ = other.forced_index_;
      thinking_open_ = other.thinking_open_;
      owns_grammar_commit_ = false;
      thinking_count_ = other.thinking_count_;
      history_ = other.history_;
      committed_gen_counts_ = other.committed_gen_counts_;
      trial_gen_counts_ = other.trial_gen_counts_;
      recent_ = other.recent_;
    }
    return *this;
  }

  RequestControlState(RequestControlState &&) noexcept = default;
  RequestControlState &operator=(RequestControlState &&) noexcept = default;

  [[nodiscard]] std::optional<std::uint32_t> forced_token() const {
    if (!thinking_open_ ||
        thinking_count_ < std::max(0, budget_->budget - 1))
      return std::nullopt;
    const auto &sequence = force_sequence();
    return std::uint32_t(sequence.at(forced_index_));
  }

  void accept(std::int32_t token) {
    if (owns_grammar_commit_ && grammar_ != nullptr) {
      grammar_->accept_committed(std::span<const std::int32_t>(&token, 1));
    }
    if (rep_window_ != 0U) {
      history_.push_back(std::uint32_t(token));
      if (history_.size() > rep_window_)
        history_.pop_front();
    }
    if (has_presence_or_freq_ && token >= 0) {
      if (owns_grammar_commit_ && committed_gen_counts_) {
        ++(*committed_gen_counts_)[std::uint32_t(token)];
      } else {
        ++trial_gen_counts_[std::uint32_t(token)];
      }
    }
    if (!budget_)
      return;
    if (const auto forced = forced_token()) {
      // A mismatched draft invalidates all subsequent probe rows. On commit
      // only the deterministic closing token can advance this state.
      if (*forced != std::uint32_t(token))
        return;
      if (++forced_index_ == force_sequence().size())
        close_thinking();
      return;
    }
    recent_.push_back(token);
    if (recent_.size() > marker_width_)
      recent_.pop_front();
    if (thinking_open_) {
      if (matches(budget_->end_token_ids)) {
        close_thinking();
      } else {
        ++thinking_count_;
      }
    } else if (matches(budget_->start_token_ids)) {
      thinking_open_ = true;
      thinking_count_ = 0;
      recent_.clear();
    }
  }

  [[nodiscard]] bool has_grammar() const noexcept { return grammar_ != nullptr; }
  [[nodiscard]] GrammarConstraint *grammar() const noexcept { return grammar_; }
  [[nodiscard]] bool is_grammar_active() const noexcept {
    return grammar_ != nullptr && grammar_->is_active();
  }
  [[nodiscard]] bool is_grammar_terminated() const noexcept {
    return grammar_ != nullptr && grammar_->is_terminated();
  }

  // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Collect up to `max_tokens`
  // consecutive deterministic tokens locked by ThinkingBudget or GrammarConstraint.
  std::size_t collect_forced_chain(
      std::size_t max_tokens, std::uint32_t vocab_size,
      std::vector<std::uint32_t> &out_tokens) const {
    out_tokens.clear();
    if (max_tokens == 0U) {
      return 0U;
    }
    if (forced_token().has_value()) {
      out_tokens.reserve(max_tokens);
      auto trial = *this;
      for (std::size_t i = 0U; i < max_tokens; ++i) {
        const auto ft = trial.forced_token();
        if (!ft.has_value() || (vocab_size > 0U && *ft >= vocab_size)) {
          break;
        }
        out_tokens.push_back(*ft);
        trial.accept(static_cast<std::int32_t>(*ft));
      }
      return out_tokens.size();
    }
    if (grammar_ != nullptr && !grammar_->is_terminated() &&
        grammar_->is_active()) {
      return grammar_->compute_forced_tokens(max_tokens, vocab_size, out_tokens);
    }
    return 0U;
  }

  [[nodiscard]] std::uint32_t prepare_grammar_bitmasks(
      std::span<const std::int32_t> draft_tokens,
      std::vector<std::uint32_t> &out_words,
      std::size_t &out_mask_words_per_row) const {
    out_words.clear();
    out_mask_words_per_row = 0;
    if (!grammar_ || grammar_->is_terminated())
      return 0U;
    const std::size_t words = grammar_->mask_words();
    if (words == 0)
      return 0U;
    const std::size_t rows = 1U + draft_tokens.size();
    out_words.assign(rows * words, 0xFFFFFFFFU);
    std::uint32_t active_mask = 0U;
    grammar_->fill_lookahead_bitmasks(draft_tokens, out_words, active_mask);
    if (active_mask == 0U) {
      out_words.clear();
      return 0U;
    }
    out_mask_words_per_row = words;
    return active_mask;
  }

  void append_penalties(std::vector<RequestPenaltyToken> &entries) const {
    if (!has_repetition_ && !has_presence_or_freq_)
      return;
    const std::size_t rep_count =
        has_repetition_ ? std::min<std::size_t>(history_.size(), rep_window_)
                        : 0U;
    const std::size_t committed_count =
        committed_gen_counts_ ? committed_gen_counts_->size() : 0U;
    std::unordered_map<std::uint32_t, std::size_t> seen;
    seen.reserve(rep_count + committed_count + trial_gen_counts_.size());
    if (rep_count != 0U) {
      const std::size_t n = history_.size();
      for (auto i = n - rep_count; i < n; ++i) {
        const auto id = history_[i];
        auto [where, inserted] = seen.try_emplace(id, entries.size());
        if (inserted)
          entries.push_back({.token = id});
        entries[where->second].repetition = sampling_->repetition_penalty;
      }
    }
    if (has_presence_or_freq_) {
      const auto add_gen = [&](std::uint32_t id, std::uint32_t cnt) {
        auto [where, inserted] = seen.try_emplace(id, entries.size());
        if (inserted)
          entries.push_back({.token = id});
        auto &entry = entries[where->second];
        entry.presence = sampling_->presence_penalty;
        entry.frequency += sampling_->frequency_penalty * static_cast<float>(cnt);
      };
      if (committed_gen_counts_) {
        for (const auto &[id, cnt] : *committed_gen_counts_) {
          add_gen(id, cnt);
        }
      }
      for (const auto &[id, cnt] : trial_gen_counts_) {
        add_gen(id, cnt);
      }
    }
  }

  [[nodiscard]] std::size_t max_penalty_tokens() const {
    if (!has_repetition_ && !has_presence_or_freq_)
      return 0U;
    const std::size_t gen_unique =
        has_presence_or_freq_
            ? std::max<std::size_t>(
                  1U, (committed_gen_counts_ ? committed_gen_counts_->size() : 0U) +
                          trial_gen_counts_.size())
            : 0U;
    return std::max(rep_window_, gen_unique);
  }
  [[nodiscard]] bool in_thinking() const noexcept { return thinking_open_; }

  // Returns true if this request may require penalty adjustment, grammar
  // bitmask intervention, or a forced thinking close within the next
  // `lookahead` sampled tokens.
  [[nodiscard]] bool needs_intervention_within(std::size_t lookahead) const noexcept {
    if (has_repetition_ || has_presence_or_freq_)
      return true;
    if (grammar_ != nullptr && (grammar_->is_active() || lookahead > 1U))
      return true;
    if (!budget_)
      return false;
    const std::int64_t limit = std::max<std::int32_t>(0, budget_->budget - 1);
    if (thinking_open_)
      return std::int64_t(thinking_count_) + std::int64_t(lookahead) > limit;
    if (budget_->start_token_ids.empty())
      return false;
    return std::int64_t(lookahead) > limit + 1;
  }

private:
  [[nodiscard]] const std::vector<std::int32_t> &force_sequence() const {
    return budget_->force_token_ids.empty() ? budget_->end_token_ids
                                           : budget_->force_token_ids;
  }
  [[nodiscard]] bool matches(std::span<const std::int32_t> ids) const {
    return !ids.empty() && ids.size() <= recent_.size() &&
           std::equal(ids.rbegin(), ids.rend(), recent_.rbegin());
  }
  void close_thinking() {
    thinking_open_ = false;
    thinking_count_ = 0;
    forced_index_ = 0;
    recent_.clear();
  }

  const SamplingSpec *sampling_;
  const ThinkingBudget *budget_;
  GrammarConstraint *grammar_ = nullptr;
  bool has_repetition_ = false;
  bool has_presence_or_freq_ = false;
  std::size_t rep_window_ = 0;
  std::size_t marker_width_ = 0, forced_index_ = 0;
  bool thinking_open_;
  bool owns_grammar_commit_ = true;
  std::int32_t thinking_count_ = 0;
  std::deque<std::uint32_t> history_;
  std::shared_ptr<std::unordered_map<std::uint32_t, std::uint32_t>>
      committed_gen_counts_;
  std::unordered_map<std::uint32_t, std::uint32_t> trial_gen_counts_;
  std::deque<std::int32_t> recent_;
};

// The raw target logits stay untouched for checkpoints and future requests.
// This slow-feature-only path reads back selected tokens (or the existing
// small top-k tie data), never the full hot vocabulary.
class RequestGpuSampler {
public:
  RequestGpuSampler(const MetalContext &context,
                    const std::filesystem::path &libraries,
                    const MetalBuffer &raw, std::uint32_t vocabulary,
                    std::size_t max_penalties)
      : context_(context), libraries_(libraries), raw_(raw), vocabulary_(vocabulary),
        max_penalties_(max_penalties),
        plan_key_("position.request." +
                  std::to_string(reinterpret_cast<std::uintptr_t>(&raw))),
        scratch_(context.make_buffer(std::uint64_t(vocabulary) * 8U * 2U)),
        sampler_(context, scratch_, vocabulary, 8, libraries,
                 plan_key_ + ".sample") {
    if (max_penalties != 0) {
      penalties_.emplace(context.make_buffer(
          std::uint64_t(max_penalties) * 8U * sizeof(RequestPenaltyToken)));
    }
  }

  void ensure_penalty_capacity(std::size_t capacity) {
    if (capacity == 0 || (penalties_ && capacity <= max_penalties_))
      return;
    const std::size_t grown =
        max_penalties_ > 0 ? std::max(capacity, max_penalties_ * 2U) : capacity;
    max_penalties_ = std::min<std::size_t>(grown, vocabulary_);
    penalties_.emplace(context_.make_buffer(
        std::uint64_t(max_penalties_) * 8U * sizeof(RequestPenaltyToken)));
    for (auto &adjust : adjustments_)
      adjust.reset();
  }

  void ensure_bitmask_capacity(std::size_t words_per_row) {
    const std::size_t required = std::max<std::size_t>(
        words_per_row, (std::size_t(vocabulary_) + 31U) / 32U);
    if (required == 0 || (bitmasks_ && required == mask_words_per_row_))
      return;
    mask_words_per_row_ = required;
    bitmasks_.emplace(context_.make_buffer(
        std::uint64_t(mask_words_per_row_) * 8U * sizeof(std::uint32_t)));
    for (auto &k : bitmask_kernels_)
      k.reset();
  }

  [[nodiscard]] PositionSamplingResult sample(
      std::span<const PositionSamplingRow> rows,
      std::span<const std::array<std::uint32_t, 2>> ranges,
      std::span<const RequestPenaltyToken> entries, std::uint32_t source_row,
      std::span<const std::uint32_t> bitmask_words = {},
      std::size_t mask_words_per_row = 0,
      std::uint32_t active_rows_mask = 0U) {
    auto &copy = copies_.at(rows.size() - 1);
    if (!copy)
      copy.emplace(make_copy(rows.size()));
    const auto width = std::uint32_t(rows.size());
    std::memcpy(copy->profile.parameter_data.data() + copy->source_offset,
                &source_row, sizeof(source_row));
    copy->profile.parameters.write("step", copy->profile.parameter_data);
    MetalSubmission pre = dispatch(copy->profile);
    if (!entries.empty()) {
      std::size_t max_row_entries = 0U;
      for (const auto &rg : ranges) {
        max_row_entries = std::max<std::size_t>(max_row_entries, rg[1]);
      }
      const std::size_t min_per_row_for_total = (entries.size() + 7U) / 8U;
      const std::size_t needed = std::max<std::size_t>(
          std::min<std::size_t>(kMaxRepetitionContextSize, vocabulary_),
          std::max(max_row_entries, min_per_row_for_total));
      ensure_penalty_capacity(needed);
      if (!penalties_ || entries.size_bytes() > penalties_->size())
        throw std::logic_error("request penalty staging exceeded");
      penalties_->write(std::as_bytes(entries));
      auto &adjust = adjustments_.at(width - 1);
      if (!adjust)
        adjust.emplace(make_adjust(width));
      std::memcpy(adjust->profile.parameter_data.data() + adjust->source_offset,
                  ranges.data(), ranges.size_bytes());
      adjust->profile.parameters.write("step", adjust->profile.parameter_data);
      const auto update = dispatch(adjust->profile);
      pre.dispatch_count += update.dispatch_count;
      pre.timing.gpu_ms += update.timing.gpu_ms;
      pre.timing.wall_ms += update.timing.wall_ms;
    }
    const std::uint32_t row_mask =
        active_rows_mask & ((1U << width) - 1U);
    if (row_mask != 0U && !bitmask_words.empty() && mask_words_per_row > 0) {
      ensure_bitmask_capacity(mask_words_per_row);
      if (!bitmasks_ ||
          bitmask_words.size() < std::size_t(width) * mask_words_per_row ||
          bitmask_words.size_bytes() > bitmasks_->size()) {
        throw std::logic_error("request grammar bitmask staging invalid");
      }
      if (mask_words_per_row == mask_words_per_row_) {
        bitmasks_->write(std::as_bytes(
            bitmask_words.first(std::size_t(width) * mask_words_per_row)));
      } else {
        std::vector<std::uint32_t> padded(
            std::size_t(width) * mask_words_per_row_, 0U);
        for (std::uint32_t r = 0; r < width; ++r) {
          std::memcpy(padded.data() + std::size_t(r) * mask_words_per_row_,
                      bitmask_words.data() + std::size_t(r) * mask_words_per_row,
                      mask_words_per_row * sizeof(std::uint32_t));
        }
        bitmasks_->write(std::as_bytes(std::span<const std::uint32_t>(padded)));
      }
      auto &mask_k = bitmask_kernels_.at(width - 1);
      if (!mask_k)
        mask_k.emplace(make_bitmask(width));
      std::memcpy(mask_k->profile.parameter_data.data() + mask_k->source_offset,
                  &row_mask, sizeof(row_mask));
      mask_k->profile.parameters.write("step", mask_k->profile.parameter_data);
      const auto masked = dispatch(mask_k->profile);
      pre.dispatch_count += masked.dispatch_count;
      pre.timing.gpu_ms += masked.timing.gpu_ms;
      pre.timing.wall_ms += masked.timing.wall_ms;
    }
    auto result = sampler_.sample(rows);
    result.submission.dispatch_count += pre.dispatch_count;
    result.submission.timing.gpu_ms += pre.timing.gpu_ms;
    result.submission.timing.wall_ms += pre.timing.wall_ms;
    return result;
  }

  [[nodiscard]] PositionSamplingResult sample_cached(
      const PositionSamplingRow &row, std::span<const std::byte> raw,
      std::span<const RequestPenaltyToken> entries,
      std::span<const std::uint32_t> bitmask_words = {},
      std::size_t mask_words_per_row = 0,
      std::uint32_t active_rows_mask = 0U) {
    if (raw.size_bytes() != std::uint64_t(vocabulary_) * 2U)
      throw std::logic_error("cached request anchor logits unavailable");
    scratch_.write(raw);
    MetalSubmission updated{};
    if (!entries.empty()) {
      const std::size_t needed = std::max<std::size_t>(
          std::min<std::size_t>(kMaxRepetitionContextSize, vocabulary_),
          entries.size());
      ensure_penalty_capacity(needed);
      if (!penalties_ || entries.size_bytes() > penalties_->size())
        throw std::logic_error("cached request penalty staging exceeded");
      penalties_->write(std::as_bytes(entries));
      auto &adjust = adjustments_.front();
      if (!adjust)
        adjust.emplace(make_adjust(1));
      const std::array<std::uint32_t, 2> range{0U, std::uint32_t(entries.size())};
      std::memcpy(adjust->profile.parameter_data.data() + adjust->source_offset,
                  range.data(), sizeof(range));
      adjust->profile.parameters.write("step", adjust->profile.parameter_data);
      updated = dispatch(adjust->profile);
    }
    const std::uint32_t row_mask = active_rows_mask & 1U;
    if (row_mask != 0U && !bitmask_words.empty() && mask_words_per_row > 0) {
      ensure_bitmask_capacity(mask_words_per_row);
      if (!bitmasks_ || bitmask_words.size() < mask_words_per_row ||
          mask_words_per_row * sizeof(std::uint32_t) > bitmasks_->size()) {
        throw std::logic_error("cached request grammar bitmask staging invalid");
      }
      if (mask_words_per_row == mask_words_per_row_) {
        bitmasks_->write(
            std::as_bytes(bitmask_words.first(mask_words_per_row)));
      } else {
        std::vector<std::uint32_t> padded(mask_words_per_row_, 0U);
        std::memcpy(padded.data(), bitmask_words.data(),
                    mask_words_per_row * sizeof(std::uint32_t));
        bitmasks_->write(std::as_bytes(std::span<const std::uint32_t>(padded)));
      }
      auto &mask_k = bitmask_kernels_.front();
      if (!mask_k)
        mask_k.emplace(make_bitmask(1));
      std::memcpy(mask_k->profile.parameter_data.data() + mask_k->source_offset,
                  &row_mask, sizeof(row_mask));
      mask_k->profile.parameters.write("step", mask_k->profile.parameter_data);
      const auto masked = dispatch(mask_k->profile);
      updated.dispatch_count += masked.dispatch_count;
      updated.timing.gpu_ms += masked.timing.gpu_ms;
      updated.timing.wall_ms += masked.timing.wall_ms;
    }
    auto result = sampler_.sample(std::span(&row, 1));
    result.submission.dispatch_count += updated.dispatch_count;
    result.submission.timing.gpu_ms += updated.timing.gpu_ms;
    result.submission.timing.wall_ms += updated.timing.wall_ms;
    return result;
  }

private:
  struct Kernel {
    forward::Profile profile;
    std::uint64_t source_offset;
  };

  [[nodiscard]] Kernel make_copy(std::size_t rows) {
    forward::Encoder program(context_, libraries_, std::uint32_t(rows),
                             plan_key_ + ".copy." + std::to_string(rows));
    auto &copy = program.emit("position_sampling", "omlx_m5_position_copy_raw_logits",
                              {.width = vocabulary_, .height = rows}, {.width = 256},
                              {{&raw_, 0, raw_.size()}, {&scratch_, 0, scratch_.size()}});
    program.constant(copy, 2, forward::words({vocabulary_, std::uint32_t(rows)}));
    const auto offset = program.dynamic(copy, 3, forward::words({0U}));
    return {program.finish(true), offset};
  }

  [[nodiscard]] Kernel make_adjust(std::size_t rows) {
    forward::Encoder program(context_, libraries_, std::uint32_t(rows),
                             plan_key_ + ".penalties." + std::to_string(rows));
    auto &update = program.emit("position_sampling", "omlx_m5_position_apply_sparse_penalties",
                                {.width = max_penalties_, .height = rows}, {.width = 32},
                                {{&scratch_, 0, scratch_.size()},
                                 {&*penalties_, 0, penalties_->size()}});
    const auto offset = program.dynamic(update, 2, std::vector<std::byte>(rows * 8U));
    program.constant(update, 3, forward::words({vocabulary_, std::uint32_t(rows)}));
    return {program.finish(true), offset};
  }

  [[nodiscard]] Kernel make_bitmask(std::size_t rows) {
    forward::Encoder program(context_, libraries_, std::uint32_t(rows),
                             plan_key_ + ".bitmask." + std::to_string(rows));
    auto &apply = program.emit("position_sampling", "omlx_m5_position_apply_logit_bitmask",
                               {.width = vocabulary_, .height = rows}, {.width = 256},
                               {{&scratch_, 0, scratch_.size()},
                                {&*bitmasks_, 0, bitmasks_->size()}});
    const auto offset = program.dynamic(apply, 2, forward::words({0U}));
    program.constant(apply, 3,
                     forward::words({vocabulary_, std::uint32_t(rows),
                                     std::uint32_t(mask_words_per_row_), 0U}));
    return {program.finish(true), offset};
  }

  [[nodiscard]] MetalSubmission dispatch(forward::Profile &profile) const {
    if (profile.icb)
      return context_.replay_icb(*profile.icb);
    const std::array calls{MetalCommandInvocation{
        .plan = &profile.plan, .bindings = profile.bindings, .parameters = &profile.parameters}};
    return context_.execute_batch(calls);
  }

  const MetalContext &context_;
  const std::filesystem::path &libraries_;
  const MetalBuffer &raw_;
  std::uint32_t vocabulary_;
  std::size_t max_penalties_;
  std::size_t mask_words_per_row_ = 0;
  std::string plan_key_;
  MetalBuffer scratch_;
  std::optional<MetalBuffer> penalties_;
  std::optional<MetalBuffer> bitmasks_;
  PositionKeyedSampler sampler_;
  std::array<std::optional<Kernel>, 8> copies_{}, adjustments_{}, bitmask_kernels_{};
};

} // namespace omlx::m5::detail
