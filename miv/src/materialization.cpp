#include "omlx_m5/materialization.h"
#include "omlx_m5/uma_memory_arbiter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace omlx::m5 {
namespace {

bool is_power_of_two(std::uint64_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                          std::string_view label) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(std::string(label) + " overflow");
  }
  return left + right;
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               std::string_view label) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(label) + " overflow");
  }
  return left * right;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment,
                       std::string_view label) {
  if (!is_power_of_two(alignment)) {
    throw std::invalid_argument(std::string(label) + " alignment is invalid");
  }
  const auto mask = alignment - 1;
  if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
    throw std::overflow_error(std::string(label) + " alignment overflow");
  }
  return (value + mask) & ~mask;
}

std::uint64_t flattened_rows(const ArtifactObject &object) {
  if (object.shape.size() < 2) {
    return 1;
  }
  std::uint64_t rows = 1;
  for (std::size_t index = 0; index + 1 < object.shape.size(); ++index) {
    if (object.shape[index] == 0) {
      throw std::runtime_error("materialized object dimension is zero");
    }
    rows = checked_multiply(rows, object.shape[index], "materialized rows");
  }
  return rows;
}

std::array<bool, 5>
selected_component_mask(std::span<const ModelComponent> components) {
  if (components.empty()) {
    throw std::invalid_argument("materialization component set is empty");
  }
  std::array<bool, 5> selected{};
  for (const auto component : components) {
    const auto index = static_cast<std::size_t>(component);
    if (index >= selected.size() || selected[index]) {
      throw std::invalid_argument(
          "materialization component set is invalid or duplicated");
    }
    selected[index] = true;
  }
  return selected;
}

bool component_selected(const std::array<bool, 5> &selected,
                        ModelComponent component) {
  return selected.at(static_cast<std::size_t>(component));
}

bool same_segment(const WeightArenaSegmentPlan &left,
                  const WeightArenaSegmentPlan &right) {
  return left.index == right.index && left.bytes == right.bytes &&
         left.upload_bytes == right.upload_bytes &&
         left.padding_bytes == right.padding_bytes;
}

bool same_placement(const WeightPlanePlacement &left,
                    const WeightPlanePlacement &right) {
  return left.object_id == right.object_id &&
         left.object_name == right.object_name &&
         left.plane_kind == right.plane_kind &&
         left.segment_index == right.segment_index &&
         left.offset == right.offset && left.bytes == right.bytes &&
         left.alignment == right.alignment &&
         left.source_plane_offset == right.source_plane_offset &&
         left.expert_begin == right.expert_begin &&
         left.expert_count == right.expert_count;
}

bool same_plan(const ModelMaterializationPlan &left,
               const ModelMaterializationPlan &right) {
  return left.source == right.source &&
         left.options.components == right.options.components &&
         left.options.max_segment_bytes == right.options.max_segment_bytes &&
         left.options.expert_slice_threshold_bytes ==
             right.options.expert_slice_threshold_bytes &&
         left.options.plane_alignment == right.options.plane_alignment &&
         left.options.require_verified_payload ==
             right.options.require_verified_payload &&
         left.device_max_buffer_length == right.device_max_buffer_length &&
         left.upload_bytes == right.upload_bytes &&
         left.resident_bytes == right.resident_bytes &&
         left.padding_bytes == right.padding_bytes &&
         left.selected_object_count == right.selected_object_count &&
         left.selected_binding_count == right.selected_binding_count &&
         left.object_ids == right.object_ids &&
         left.segments.size() == right.segments.size() &&
         left.placements.size() == right.placements.size() &&
         std::ranges::equal(left.segments, right.segments, same_segment) &&
         std::ranges::equal(left.placements, right.placements, same_placement);
}

class MutableArenaCore final {
public:
  MutableArenaCore(const MetalContext &context, std::uint64_t capacity_bytes)
      : buffer_(context.make_buffer(capacity_bytes)) {
    stats_.capacity_bytes = capacity_bytes;
  }

  MutableMetalSlice allocate(std::uint64_t bytes, std::uint64_t alignment) {
    if (bytes == 0 || !is_power_of_two(alignment)) {
      throw std::invalid_argument("arena allocation geometry is invalid");
    }
    const auto offset = align_up(stats_.used_bytes, alignment, "arena");
    const auto end = checked_add(offset, bytes, "arena allocation");
    if (end > stats_.capacity_bytes) {
      throw std::bad_alloc();
    }
    stats_.used_bytes = end;
    stats_.peak_bytes = std::max(stats_.peak_bytes, end);
    ++stats_.allocation_count;
    return {.buffer = &buffer_, .offset = offset, .bytes = bytes};
  }

  void reset() {
    stats_.used_bytes = 0;
    ++stats_.generation;
  }

  [[nodiscard]] const MutableArenaStats &stats() const { return stats_; }
  [[nodiscard]] MetalBuffer &buffer() { return buffer_; }

private:
  MetalBuffer buffer_;
  MutableArenaStats stats_;
};

} // namespace

std::string_view to_string(ModelComponent component) {
  switch (component) {
  case ModelComponent::text:
    return "text";
  case ModelComponent::vision:
    return "vision";
  case ModelComponent::mtp:
    return "mtp";
  case ModelComponent::ple_ngram:
    return "ple_ngram";
  case ModelComponent::speculative:
    return "speculative";
  }
  throw std::invalid_argument("unknown model component");
}

ModelComponent classify_model_component(std::string_view name) {
  const auto contains = [&](std::string_view needle) {
    return name.find(needle) != std::string_view::npos;
  };
  if (contains(".mtp.") || name.starts_with("mtp.")) {
    return ModelComponent::mtp;
  }
  if (contains(".ple_embedding.ngram_embedding.shards."))
    return ModelComponent::ple_ngram;
  // [MODEL:DeepSeek-V4.1-Flash] Route Engram SSD embedding tables to ple_ngram
  // (0 B Metal resident in mmap mode) while keeping .engram.{q,k,wkv} in text.
  if (contains(".engram.embed") || name.starts_with("engram.embed")) {
    return ModelComponent::ple_ngram;
  }
  if (contains("vision_model") || contains("vision_tower") ||
      // [MODEL:Muse-Glimmer-1.5-30B] Keep vision adapter/projection out of text component.
      contains("vision_adapter") || contains("vision_projection") ||
      name.starts_with("vision.") || contains(".vision.") ||
      name.starts_with("visual.") || contains(".visual.") ||
      contains("multi_modal_projector") || contains("mm_projector") ||
      name.starts_with("aligner.") || contains(".aligner.") ||
      name == "image_start" || name == "image_end" ||
      name == "image_newline" || contains("audio_tower") ||
      name.starts_with("talker.") || contains(".talker.")) {
    return ModelComponent::vision;
  }
  if (contains("draft_model") || contains(".draft.") || contains(".dflash") ||
      name.starts_with("dflash2.") || contains(".speculative.")) {
    return ModelComponent::speculative;
  }
  return ModelComponent::text;
}

bool resolve_auto_ple_residency(const AutoPleResidencyInputs &in) noexcept {
  const char *promote_env = std::getenv("OMLX_M5_PLE_AUTO_PROMOTE_RESIDENT");
  const bool allow_auto_promote =
      promote_env != nullptr &&
      (std::string_view(promote_env) == "1" ||
       std::string_view(promote_env) == "true");
  if (!allow_auto_promote) {
    return false;
  }
  if (in.ple_table_bytes == 0ULL) {
    return false;
  }
  if (in.peer_model_count > 0U) {
    return false;
  }
  const std::uint64_t budget_bytes =
      (in.available_uma_budget_bytes > 0ULL)
          ? in.available_uma_budget_bytes
          : compute_default_uma_memory_budget_bytes(in.physical_memory_bytes);
  if (budget_bytes == 0ULL) {
    return false;
  }
  const double hwm_ratio =
      std::isfinite(in.high_watermark_ratio)
          ? std::clamp(in.high_watermark_ratio, 0.50, 0.98)
          : 0.90;
  const auto safe_hwm = static_cast<std::uint64_t>(
      static_cast<double>(budget_bytes) * hwm_ratio);
  return in.base_model_and_runtime_bytes <= safe_hwm &&
         in.ple_table_bytes <= safe_hwm - in.base_model_and_runtime_bytes;
}

ModelMaterializationPlan
plan_model_materialization(const ArtifactModel &artifact,
                           const MetalContext &context,
                           MaterializationOptions options) {
  if (options.require_verified_payload &&
      !artifact.summary().payload_verified) {
    throw std::invalid_argument(
        "materialization requires a checksum-verified artifact payload");
  }
  if (options.plane_alignment < 256 ||
      !is_power_of_two(options.plane_alignment)) {
    throw std::invalid_argument(
        "materialization plane alignment must be a power of two at least 256");
  }
  auto selected = selected_component_mask(options.components);
  if (options.ple_residency != "auto" && options.ple_residency != "mmap" &&
      options.ple_residency != "resident")
    throw std::invalid_argument("ple_residency must be auto, resident or mmap");
  if (component_selected(selected, ModelComponent::text)) {
    bool select_ple = options.ple_residency == "resident";
    if (options.ple_residency == "auto") {
      std::uint64_t physical = options.physical_memory_override_bytes;
      if (physical == 0) {
        std::size_t size = sizeof(physical);
        ::sysctlbyname("hw.memsize", &physical, &size, nullptr, 0);
      }
      std::uint64_t base_bytes = 0;
      std::uint64_t ple_bytes = 0;
      for (const auto &object : artifact.objects()) {
        const auto comp = classify_model_component(object.name);
        if (comp == ModelComponent::ple_ngram) {
          for (const auto &plane : object.planes)
            ple_bytes += align_up(
                plane.bytes, std::max(options.plane_alignment, plane.alignment),
                "ple plane");
        } else if (component_selected(selected, comp)) {
          for (const auto &plane : object.planes)
            base_bytes += align_up(
                plane.bytes, std::max(options.plane_alignment, plane.alignment),
                "weight plane");
        }
      }
      const std::uint64_t base_and_runtime =
          (options.runtime_overhead_bytes <=
           std::numeric_limits<std::uint64_t>::max() - base_bytes)
              ? (base_bytes + options.runtime_overhead_bytes)
              : std::numeric_limits<std::uint64_t>::max();
      select_ple = resolve_auto_ple_residency({
          .physical_memory_bytes = physical,
          .available_uma_budget_bytes = options.memory_budget_bytes,
          .base_model_and_runtime_bytes = base_and_runtime,
          .ple_table_bytes = ple_bytes,
          .max_concurrency = options.max_concurrency,
          .max_context = options.max_context,
          .peer_model_count = options.peer_model_count,
          .high_watermark_ratio = options.high_watermark_ratio,
      });
    }
    selected[static_cast<size_t>(ModelComponent::ple_ngram)] = select_ple;
  }
  const auto device_limit = context.capabilities().max_buffer_length;
  // Apple Silicon Metal Compute ICBs (MTLIndirectComputeCommand
  // setKernelBuffer:offset:atIndex:) truncate buffer offsets >= 4 GiB without
  // triggering Metal API validation (observed on M5 Ultra 96GB with 14.2 GiB
  // Qwen3.8-27B in a single 58 GiB maxBufferLength arena). Cap default weight
  // arena segments at 2 GiB so every packed weight offset stays well within
  // the 32-bit ICB offset envelope on high-memory Apple Silicon.
  constexpr std::uint64_t kDefaultMaxWeightSegmentBytes = 2ULL << 30;
  const auto segment_limit =
      options.max_segment_bytes == 0
          ? std::min<std::uint64_t>(device_limit, kDefaultMaxWeightSegmentBytes)
          : options.max_segment_bytes;
  if (segment_limit == 0 || segment_limit > device_limit ||
      segment_limit < options.plane_alignment) {
    throw std::invalid_argument(
        "materialization segment limit is unsupported by the Metal device");
  }

  ModelMaterializationPlan plan;
  plan.source = &artifact;
  plan.options = std::move(options);
  plan.device_max_buffer_length = device_limit;
  std::unordered_set<std::uint32_t> selected_ids;
  for (const auto &object : artifact.objects()) {
    if (!component_selected(selected, classify_model_component(object.name))) {
      continue;
    }
    plan.object_ids.push_back(object.id);
    selected_ids.insert(object.id);
    // Helper to append a plane slice into weight segments.
    auto place_plane_slice = [&](const ArtifactPlane &plane,
                                 std::uint64_t src_off, std::uint64_t slice_bytes,
                                 std::uint32_t exp_begin,
                                 std::uint32_t exp_count) {
      const auto alignment =
          std::max(plan.options.plane_alignment, plane.alignment);
      const bool oversize_single_plane =
          plan.options.max_segment_bytes == 0 && slice_bytes > segment_limit &&
          slice_bytes <= device_limit;
      if (slice_bytes > segment_limit && !oversize_single_plane) {
        throw std::length_error(
            "artifact plane exceeds the Metal segment limit: " + object.name +
            "/" + plane.kind);
      }
      if (plan.segments.empty()) {
        plan.segments.push_back({.index = 0});
      }
      auto *segment = &plan.segments.back();
      auto offset = align_up(segment->bytes, alignment, "weight segment");
      if (segment->bytes != 0 &&
          (oversize_single_plane ||
           checked_add(offset, slice_bytes, "weight segment") >
               segment_limit)) {
        if (plan.segments.size() >= std::numeric_limits<std::uint32_t>::max()) {
          throw std::overflow_error("weight segment count overflow");
        }
        plan.segments.push_back(
            {.index = static_cast<std::uint32_t>(plan.segments.size())});
        segment = &plan.segments.back();
        offset = 0;
      }
      const auto padding = offset - segment->bytes;
      segment->padding_bytes =
          checked_add(segment->padding_bytes, padding, "segment padding");
      segment->upload_bytes = checked_add(segment->upload_bytes, slice_bytes,
                                          "segment upload bytes");
      segment->bytes = checked_add(offset, slice_bytes, "segment bytes");
      plan.padding_bytes =
          checked_add(plan.padding_bytes, padding, "weight padding");
      plan.upload_bytes =
          checked_add(plan.upload_bytes, slice_bytes, "weight upload bytes");
      plan.placements.push_back({
          .object_id = object.id,
          .object_name = object.name,
          .plane_kind = plane.kind,
          .segment_index = segment->index,
          .offset = offset,
          .bytes = slice_bytes,
          .alignment = alignment,
          .source_plane_offset = src_off,
          .expert_begin = exp_begin,
          .expert_count = exp_count,
      });
    };

    // [MODEL:DeepSeek-V4.1-Flash] Sub-slice rank-3 expert tensors whose
    // largest plane exceeds expert_slice_threshold_bytes (default 1.5 GiB)
    // so every ICB buffer offset remains strictly <= 2 GiB.
    bool sliced_experts = false;
    const std::uint64_t eff_slice_limit =
        plan.options.expert_slice_threshold_bytes > 0
            ? std::min<std::uint64_t>(segment_limit,
                                      plan.options.expert_slice_threshold_bytes)
            : segment_limit;
    if (plan.options.expert_slice_threshold_bytes > 0 &&
        object.shape.size() == 3 && object.shape[0] >= 2ULL &&
        object.layout != "mivfp4_expert_colocated_alias_v1") {
      const auto experts = object.shape[0];
      std::uint64_t max_plane_bytes = 0;
      bool divisible = !object.planes.empty();
      for (const auto &plane : object.planes) {
        if ((plane.bytes % experts) != 0) {
          divisible = false;
          break;
        }
        max_plane_bytes = std::max(max_plane_bytes, plane.bytes);
      }
      const auto max_per_expert = divisible ? (max_plane_bytes / experts) : 0ULL;
      if (divisible && max_plane_bytes > eff_slice_limit &&
          max_per_expert > 0 && eff_slice_limit >= max_per_expert) {
        const auto max_e_per_slice = std::min<std::uint64_t>(
            experts - 1ULL, eff_slice_limit / max_per_expert);
        const auto num_slices =
            (experts + max_e_per_slice - 1ULL) / max_e_per_slice;
        const auto experts_per_slice =
            (experts + num_slices - 1ULL) / num_slices;
        for (std::uint64_t e0 = 0; e0 < experts; e0 += experts_per_slice) {
          const auto ec = std::min<std::uint64_t>(experts_per_slice, experts - e0);
          for (const auto &plane : object.planes) {
            const auto per_e = plane.bytes / experts;
            place_plane_slice(plane, e0 * per_e, ec * per_e,
                              static_cast<std::uint32_t>(e0),
                              static_cast<std::uint32_t>(ec));
          }
        }
        sliced_experts = true;
      }
    }
    if (!sliced_experts) {
      for (const auto &plane : object.planes) {
        place_plane_slice(plane, 0ULL, plane.bytes, 0U, 0U);
      }
    }
  }
  if (plan.object_ids.empty() || plan.placements.empty()) {
    throw std::invalid_argument(
        "materialization selection contains no artifact objects");
  }
  plan.selected_object_count = plan.object_ids.size();
  plan.selected_binding_count =
      static_cast<std::uint64_t>(std::ranges::count_if(
          artifact.bindings(), [&](const ArtifactBinding &binding) {
            return selected_ids.contains(binding.object_id);
          }));
  for (const auto &segment : plan.segments) {
    plan.resident_bytes =
        checked_add(plan.resident_bytes, segment.bytes, "resident bytes");
  }
  if (plan.resident_bytes != checked_add(plan.upload_bytes, plan.padding_bytes,
                                         "resident accounting")) {
    throw std::logic_error("materialization resident accounting mismatch");
  }
  return plan;
}

class MaterializedModel::Impl {
public:
  struct PlaneStorage {
    std::string kind;
    std::uint32_t segment_index = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
  };

  struct ExpertSliceStorage {
    std::uint32_t expert_begin = 0;
    std::uint32_t expert_count = 0;
    std::vector<PlaneStorage> planes;
  };

  struct ObjectStorage {
    ArtifactObject object;
    ModelComponent component = ModelComponent::text;
    std::vector<PlaneStorage> planes;
    std::vector<ExpertSliceStorage> expert_slices;
  };

  [[nodiscard]] const ObjectStorage &object(std::uint32_t id) const {
    if (id >= objects.size() || !objects[id].has_value()) {
      throw std::out_of_range("artifact object was not materialized");
    }
    return *objects[id];
  }

  [[nodiscard]] MaterializedWeightView view(std::uint32_t id,
                                            std::uint64_t row_start,
                                            std::uint64_t row_count,
                                            bool sliced) const {
    const auto &storage = object(id);
    const auto &object_record = storage.object;
    const auto rows = flattened_rows(object_record);
    if (row_count == 0 || row_start > rows || row_count > rows - row_start) {
      throw std::out_of_range("materialized row view is out of range");
    }
    if (sliced && (object_record.shape.size() < 2 ||
                   object_record.format.starts_with("direct_"))) {
      throw std::invalid_argument(
          "row views require a quantized rank-2 or rank-3 parent");
    }
    // [MODEL:DeepSeek-V4.1-Flash] Dispatch expert-sliced storage views.
    if (!storage.expert_slices.empty()) {
      if (!sliced || object_record.shape.size() != 3 ||
          row_count != object_record.shape[1] ||
          (row_start % object_record.shape[1]) != 0) {
        throw std::logic_error(
            "materialized expert tensor is sub-sliced; use expert_view or expert_slice_view");
      }
      const auto expert = row_start / object_record.shape[1];
      const ExpertSliceStorage *found = nullptr;
      for (const auto &es : storage.expert_slices) {
        if (expert >= es.expert_begin &&
            expert < static_cast<std::uint64_t>(es.expert_begin) + es.expert_count) {
          found = &es;
          break;
        }
      }
      if (found == nullptr) {
        throw std::out_of_range("expert slice lookup failed");
      }
      const auto local_expert = expert - found->expert_begin;
      MaterializedWeightView result{
          .object_id = object_record.id,
          .component = storage.component,
          .name = object_record.name,
          .format = object_record.format,
          .layout = object_record.layout,
          .parent_shape = object_record.shape,
          .padded_k = object_record.padded_k,
          .row_start = row_start,
          .row_count = row_count,
          .in_features =
              object_record.shape.empty() ? 0 : object_record.shape.back(),
          .planes = {},
          .input_transform = object_record.input_transform,
      };
      result.planes.reserve(found->planes.size());
      const auto slice_rows = checked_multiply(
          found->expert_count, object_record.shape[1], "slice rows");
      const bool per_expert_plane =
          object_record.layout == "mivt_expert_tile16_q4_v1" ||
          object_record.layout == "mivfp4_expert_nax_lane_g64_v2" ||
          object_record.layout == "oq_expert_nax_lane_g64_v2" ||
          object_record.layout == "mivfp4_expert_gate_up_colocated_g64_v1";
      for (const auto &plane : found->planes) {
        std::uint64_t stride = 0;
        if (plane.bytes % slice_rows == 0) {
          stride = plane.bytes / slice_rows;
        }
        std::uint64_t offset = plane.offset;
        std::uint64_t bytes = plane.bytes;
        if (per_expert_plane && (plane.bytes % found->expert_count) == 0) {
          const auto expert_bytes = plane.bytes / found->expert_count;
          offset = checked_add(
              offset,
              checked_multiply(local_expert, expert_bytes, "expert plane offset"),
              "expert plane view offset");
          bytes = expert_bytes;
        } else {
          if (stride == 0) {
            throw std::runtime_error(
                "materialized expert slice plane has no integral stride");
          }
          offset = checked_add(
              offset,
              checked_multiply(local_expert * row_count, stride,
                               "expert slice row offset"),
              "expert slice view offset");
          bytes = checked_multiply(row_count, stride, "expert slice view bytes");
        }
        result.planes.push_back({
            .kind = plane.kind,
            .buffer = &segments.at(plane.segment_index),
            .segment_index = plane.segment_index,
            .offset = offset,
            .bytes = bytes,
            .row_stride = stride,
        });
      }
      return result;
    }
    MaterializedWeightView result{
        .object_id = object_record.id,
        .component = storage.component,
        .name = object_record.name,
        .format = object_record.format,
        .layout = object_record.layout,
        .parent_shape = object_record.shape,
        .padded_k = object_record.padded_k,
        .row_start = row_start,
        .row_count = row_count,
        .in_features =
            object_record.shape.empty() ? 0 : object_record.shape.back(),
        .planes = {},
        .input_transform = object_record.input_transform,
    };
    result.planes.reserve(storage.planes.size());
    for (const auto &plane : storage.planes) {
      std::uint64_t stride = 0;
      std::uint64_t offset = plane.offset;
      std::uint64_t bytes = plane.bytes;
      if (object_record.shape.size() >= 2 && plane.bytes % rows == 0) {
        stride = plane.bytes / rows;
      }
      if (sliced) {
        if ((object_record.layout == "mivt_expert_tile16_q4_v1" ||
             object_record.layout == "mivfp4_expert_nax_lane_g64_v2" ||
             object_record.layout == "oq_expert_nax_lane_g64_v2") &&
            object_record.shape.size() == 3 &&
            row_count == object_record.shape[1] &&
            (row_start % row_count) == 0 &&
            (plane.bytes % object_record.shape[0]) == 0) {
          const auto expert = row_start / row_count;
          const auto expert_bytes = plane.bytes / object_record.shape[0];
          offset = checked_add(
              offset, checked_multiply(expert, expert_bytes, "expert plane offset"),
              "expert plane view offset");
          bytes = expert_bytes;
        } else {
          if (stride == 0) {
            throw std::runtime_error(
                "materialized plane has no integral row stride");
          }
          offset = checked_add(
              offset, checked_multiply(row_start, stride, "plane row offset"),
              "plane view offset");
          bytes = checked_multiply(row_count, stride, "plane view bytes");
        }
      }
      result.planes.push_back({
          .kind = plane.kind,
          .buffer = &segments.at(plane.segment_index),
          .segment_index = plane.segment_index,
          .offset = offset,
          .bytes = bytes,
          .row_stride = stride,
      });
    }
    return result;
  }

  std::vector<MetalBuffer> segments;
  std::vector<std::optional<ObjectStorage>> objects;
  std::unordered_map<std::string, std::uint32_t> object_ids;
  std::vector<ArtifactBinding> bindings;
  std::unordered_map<std::string, std::size_t> binding_indices;
  MaterializationStats stats;
};

MaterializedModel::MaterializedModel() = default;
MaterializedModel::MaterializedModel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
MaterializedModel::MaterializedModel(MaterializedModel &&) noexcept = default;
MaterializedModel &
MaterializedModel::operator=(MaterializedModel &&) noexcept = default;
MaterializedModel::~MaterializedModel() = default;

bool MaterializedModel::valid() const { return impl_ != nullptr; }

const MaterializationStats &MaterializedModel::stats() const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  return impl_->stats;
}

std::uint64_t MaterializedModel::segment_count() const {
  return impl_ == nullptr ? 0 : impl_->segments.size();
}

const MetalBuffer &MaterializedModel::segment(std::uint32_t index) const {
  if (impl_ == nullptr || index >= impl_->segments.size()) {
    throw std::out_of_range("materialized weight segment is out of range");
  }
  return impl_->segments[index];
}

bool MaterializedModel::has_object(std::uint32_t object_id) const {
  return impl_ != nullptr && object_id < impl_->objects.size() &&
         impl_->objects[object_id].has_value();
}

bool MaterializedModel::has_object(std::string_view name) const {
  return impl_ != nullptr && impl_->object_ids.contains(std::string(name));
}

MaterializedWeightView
MaterializedModel::parent_view(std::uint32_t object_id) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto &object = impl_->object(object_id).object;
  return impl_->view(object_id, 0, flattened_rows(object), false);
}

MaterializedWeightView
MaterializedModel::parent_view(std::string_view name) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto found = impl_->object_ids.find(std::string(name));
  if (found == impl_->object_ids.end()) {
    throw std::out_of_range("unknown materialized object: " +
                            std::string(name));
  }
  return parent_view(found->second);
}

MaterializedWeightView
MaterializedModel::fused_parent_row_view(std::uint32_t object_id,
                                         std::uint64_t row_start,
                                         std::uint64_t row_count) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  return impl_->view(object_id, row_start, row_count, true);
}

MaterializedWeightView
MaterializedModel::expert_view(std::uint32_t object_id,
                               std::uint64_t expert) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto &object = impl_->object(object_id).object;
  if (object.shape.size() != 3 || expert >= object.shape[0]) {
    throw std::invalid_argument(
        "expert view requires a valid rank-3 expert parent");
  }
  const auto rows_per_expert = object.shape[1];
  return impl_->view(
      object_id, checked_multiply(expert, rows_per_expert, "expert row start"),
      rows_per_expert, true);
}

MaterializedWeightView MaterializedModel::expert_row_view(
    std::uint32_t object_id, std::uint64_t expert, std::uint64_t row) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto &object = impl_->object(object_id).object;
  if (object.shape.size() != 3 || expert >= object.shape[0] ||
      row >= object.shape[1]) {
    throw std::invalid_argument(
        "expert row view requires valid expert and row indices");
  }
  const auto row_start =
      checked_add(checked_multiply(expert, object.shape[1], "expert row start"),
                  row, "expert row start");
  return impl_->view(object_id, row_start, 1, true);
}

std::uint64_t
MaterializedModel::expert_slice_count(std::uint32_t object_id) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto &storage = impl_->object(object_id);
  if (!storage.expert_slices.empty()) {
    return storage.expert_slices.size();
  }
  return storage.object.shape.size() == 3 ? 1ULL : 0ULL;
}

MaterializedExpertSliceView
MaterializedModel::expert_slice_view(std::uint32_t object_id,
                                     std::uint64_t slice_index) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto &storage = impl_->object(object_id);
  const auto &object_record = storage.object;
  if (object_record.shape.size() != 3) {
    throw std::invalid_argument(
        "expert slice view requires a rank-3 expert parent");
  }
  if (storage.expert_slices.empty()) {
    if (slice_index != 0) {
      throw std::out_of_range("expert slice index is out of range");
    }
    return {
        .expert_begin = 0U,
        .expert_count = static_cast<std::uint32_t>(object_record.shape[0]),
        .weight = parent_view(object_id),
    };
  }
  if (slice_index >= storage.expert_slices.size()) {
    throw std::out_of_range("expert slice index is out of range");
  }
  const auto &es = storage.expert_slices[slice_index];
  MaterializedWeightView w{
      .object_id = object_record.id,
      .component = storage.component,
      .name = object_record.name,
      .format = object_record.format,
      .layout = object_record.layout,
      .parent_shape = object_record.shape,
      .padded_k = object_record.padded_k,
      .row_start =
          checked_multiply(es.expert_begin, object_record.shape[1], "slice row start"),
      .row_count =
          checked_multiply(es.expert_count, object_record.shape[1], "slice row count"),
      .in_features =
          object_record.shape.empty() ? 0 : object_record.shape.back(),
      .planes = {},
      .input_transform = object_record.input_transform,
  };
  w.planes.reserve(es.planes.size());
  for (const auto &plane : es.planes) {
    const std::uint64_t stride =
        (w.row_count > 0 && plane.bytes % w.row_count == 0)
            ? (plane.bytes / w.row_count)
            : 0ULL;
    w.planes.push_back({
        .kind = plane.kind,
        .buffer = &impl_->segments.at(plane.segment_index),
        .segment_index = plane.segment_index,
        .offset = plane.offset,
        .bytes = plane.bytes,
        .row_stride = stride,
    });
  }
  return {
      .expert_begin = es.expert_begin,
      .expert_count = es.expert_count,
      .weight = std::move(w),
  };
}

MaterializedBindingView
MaterializedModel::binding_view(std::string_view name) const {
  if (impl_ == nullptr) {
    throw std::logic_error("materialized model is empty");
  }
  const auto found = impl_->binding_indices.find(std::string(name));
  if (found == impl_->binding_indices.end()) {
    throw std::out_of_range("unknown materialized binding: " +
                            std::string(name));
  }
  const auto &binding = impl_->bindings.at(found->second);
  return {.binding = binding, .weight = parent_view(binding.object_id)};
}

MaterializedModel materialize_model(
    const ArtifactModel &artifact, ModelMaterializationPlan &&plan,
    const MetalContext &context,
    ArtifactModel::ByteProgressCallback progress_cb) {
  if (!artifact.summary().payload_verified) {
    throw std::invalid_argument(
        "materialization requires a checksum-verified artifact payload");
  }
  if (plan.source != &artifact) {
    throw std::invalid_argument(
        "materialization plan belongs to another artifact load session");
  }
  const auto expected =
      plan_model_materialization(artifact, context, plan.options);
  if (!same_plan(plan, expected)) {
    throw std::invalid_argument(
        "materialization plan was modified or is stale");
  }

  auto impl = std::make_unique<MaterializedModel::Impl>();
  impl->objects.resize(artifact.objects().size());
  impl->segments.reserve(plan.segments.size());
  for (const auto &segment : plan.segments) {
    impl->segments.push_back(context.make_buffer(segment.bytes));
  }
  for (const auto object_id : plan.object_ids) {
    const auto &object = artifact.object(object_id);
    MaterializedModel::Impl::ObjectStorage storage;
    storage.object = object;
    storage.component = classify_model_component(object.name);
    storage.planes.reserve(object.planes.size());
    impl->object_ids.emplace(object.name, object.id);
    impl->objects[object.id] = std::move(storage);
  }
  std::vector<std::byte> staging;
  const bool has_engram =
      std::ranges::any_of(artifact.objects(), [](const auto &o) {
        return o.layout == "oq_rowsplit_k32_v1" ||
               o.layout == "engram_row_interleaved_v1";
      });
  std::uint64_t uploaded_bytes = 0;
  const std::uint64_t total_upload_bytes = plan.upload_bytes;
  const bool stream_via_pread =
      has_engram || total_upload_bytes >= (2ULL << 30);
  struct NocacheFdGuard {
    int fd = -1;
    ~NocacheFdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
    NocacheFdGuard(const NocacheFdGuard &) = delete;
    NocacheFdGuard &operator=(const NocacheFdGuard &) = delete;
    explicit NocacheFdGuard(int value) noexcept : fd(value) {}
  } nocache_fd(stream_via_pread ? artifact.open_nocache_descriptor() : -1);
  auto last_emit = std::chrono::steady_clock::now();
  if (progress_cb && total_upload_bytes > 0) {
    progress_cb(0, total_upload_bytes);
  }
  auto maybe_emit_upload = [&](bool force) {
    if (!progress_cb || total_upload_bytes == 0) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!force &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_emit)
                .count() < 80) {
      return;
    }
    last_emit = now;
    progress_cb(std::min(uploaded_bytes, total_upload_bytes),
                total_upload_bytes);
  };
  for (const auto &placement : plan.placements) {
    const auto &object = artifact.object(placement.object_id);
    const auto &plane = artifact.plane(object, placement.plane_kind);
    if (object.name != placement.object_name ||
        placement.source_plane_offset > plane.bytes ||
        placement.bytes > plane.bytes - placement.source_plane_offset ||
        placement.segment_index >= impl->segments.size()) {
      throw std::logic_error("materialization placement contract mismatch");
    }
    auto &storage = *impl->objects.at(object.id);
    if (stream_via_pread) {
      for (uint64_t off = 0; off < placement.bytes;) {
        staging.resize(std::min<uint64_t>(8ULL << 20, placement.bytes - off));
        if (nocache_fd.fd >= 0) {
          artifact.read_plane_chunk_from_fd(
              nocache_fd.fd, plane, placement.source_plane_offset + off, staging);
        } else {
          artifact.read_plane_chunk(plane, placement.source_plane_offset + off,
                                    staging);
        }
        context.upload_into(impl->segments[placement.segment_index], staging,
                            placement.offset + off);
        off += staging.size();
        uploaded_bytes += staging.size();
        maybe_emit_upload(false);
      }
    } else {
      const auto src_span = artifact.plane_bytes(object, plane).subspan(
          static_cast<std::size_t>(placement.source_plane_offset),
          static_cast<std::size_t>(placement.bytes));
      context.upload_into(impl->segments[placement.segment_index], src_span,
                          placement.offset);
      uploaded_bytes += placement.bytes;
      maybe_emit_upload(false);
    }
    MaterializedModel::Impl::PlaneStorage ps{
        .kind = plane.kind,
        .segment_index = placement.segment_index,
        .offset = placement.offset,
        .bytes = placement.bytes,
    };
    if (placement.expert_count > 0) {
      auto &slices = storage.expert_slices;
      if (slices.empty() || slices.back().expert_begin != placement.expert_begin ||
          slices.back().expert_count != placement.expert_count) {
        slices.push_back({.expert_begin = placement.expert_begin,
                          .expert_count = placement.expert_count,
                          .planes = {}});
      }
      slices.back().planes.push_back(std::move(ps));
    } else {
      storage.planes.push_back(std::move(ps));
    }
  }
  maybe_emit_upload(true);
  for (const auto object_id : plan.object_ids) {
    const auto &storage = *impl->objects.at(object_id);
    const bool ok =
        storage.expert_slices.empty()
            ? (storage.planes.size() == storage.object.planes.size())
            : std::ranges::all_of(storage.expert_slices, [&](const auto &es) {
                return es.planes.size() == storage.object.planes.size();
              });
    if (!ok) {
      throw std::logic_error(
          "materialized object plane coverage is incomplete");
    }
  }
  for (const auto &binding : artifact.bindings()) {
    if (!impl->objects.at(binding.object_id).has_value()) {
      continue;
    }
    const auto index = impl->bindings.size();
    if (!impl->binding_indices.emplace(binding.name, index).second) {
      throw std::logic_error("materialized binding is duplicated");
    }
    impl->bindings.push_back(binding);
  }
  impl->stats = {
      .selected_object_count = plan.selected_object_count,
      .selected_binding_count = plan.selected_binding_count,
      .segment_count = plan.segments.size(),
      .upload_operations = plan.placements.size(),
      .uploaded_bytes = plan.upload_bytes,
      .resident_bytes = plan.resident_bytes,
      .padding_bytes = plan.padding_bytes,
  };
  return MaterializedModel(std::move(impl));
}

class WorkspaceArena::Impl {
public:
  Impl(const MetalContext &context, std::uint64_t capacity_bytes)
      : arena(context, capacity_bytes) {}

  MutableArenaCore arena;
};

WorkspaceArena::WorkspaceArena(const MetalContext &context,
                               std::uint64_t capacity_bytes)
    : impl_(std::make_unique<Impl>(context, capacity_bytes)) {}
WorkspaceArena::WorkspaceArena(WorkspaceArena &&) noexcept = default;
WorkspaceArena &WorkspaceArena::operator=(WorkspaceArena &&) noexcept = default;
WorkspaceArena::~WorkspaceArena() = default;

MutableMetalSlice WorkspaceArena::allocate(std::uint64_t bytes,
                                           std::uint64_t alignment) {
  return impl_->arena.allocate(bytes, alignment);
}

void WorkspaceArena::reset() { impl_->arena.reset(); }

const MutableArenaStats &WorkspaceArena::stats() const {
  return impl_->arena.stats();
}

MetalBuffer &WorkspaceArena::buffer() { return impl_->arena.buffer(); }

class StateArena::Impl {
public:
  Impl(const MetalContext &context, std::uint64_t capacity_bytes)
      : arena(context, capacity_bytes) {}

  MutableArenaCore arena;
};

StateArena::StateArena(const MetalContext &context,
                       std::uint64_t capacity_bytes)
    : impl_(std::make_unique<Impl>(context, capacity_bytes)) {}
StateArena::StateArena(StateArena &&) noexcept = default;
StateArena &StateArena::operator=(StateArena &&) noexcept = default;
StateArena::~StateArena() = default;

MutableMetalSlice StateArena::allocate(std::uint64_t bytes,
                                       std::uint64_t alignment) {
  return impl_->arena.allocate(bytes, alignment);
}

void StateArena::reset() { impl_->arena.reset(); }

const MutableArenaStats &StateArena::stats() const {
  return impl_->arena.stats();
}

MetalBuffer &StateArena::buffer() { return impl_->arena.buffer(); }

} // namespace omlx::m5
