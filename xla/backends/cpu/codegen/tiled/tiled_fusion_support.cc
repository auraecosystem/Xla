/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"

#include "absl/status/status.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

bool IsSupportedShape(const Shape& shape) {
  bool is_supported = true;
  ShapeUtil::ForEachSubshape(shape, [&](const Shape& subshape,
                                        const ShapeIndex& /*index*/) {
    if (subshape.IsArray() && !IsSupportedTilingType(subshape.element_type())) {
      is_supported = false;
    }
  });
  return is_supported;
}

bool HasComplexType(const HloInstruction& inst) {
  if (primitive_util::IsComplexType(inst.shape().element_type())) {
    return true;
  }
  for (const HloInstruction* operand : inst.operands()) {
    if (primitive_util::IsComplexType(operand->shape().element_type())) {
      return true;
    }
  }
  return false;
}

bool IsSupportedInstruction(const HloInstruction& inst) {
  HloOpcode opcode = inst.opcode();
  switch (opcode) {
    case HloOpcode::kConvert: {
      PrimitiveType operand_type = inst.operand(0)->shape().element_type();
      PrimitiveType result_type = inst.shape().element_type();
      // TODO(b/480995909): Remove this once JAX does not rely on convert from
      // PRED to U8 not clamping the value to the [0, 1] range. This lowering
      // would actually do (correct) clamping, but JAX has a test that
      // essentially checks that PRED storage is 8 bit, and it uses (broken)
      // Convert semantics instead of BitcastConvert, because BitcastConvert
      // with PRED types (assuming 8 bit storage for PRED) is not completely
      // supported on all backends yet.
      return !(operand_type == PRED && result_type == U8);
    }
    case HloOpcode::kBitcast: {
      if (ShapeUtil::ElementsIn(inst.operand(0)->shape()) !=
          ShapeUtil::ElementsIn(inst.shape())) {
        return false;
      }
      PrimitiveType operand_type = inst.operand(0)->shape().element_type();
      PrimitiveType result_type = inst.shape().element_type();
      // TiledFusionEmitter uses i1 type for PRED, whereas the BitcastConvert
      // semantics for PRED types require 8 bit storage.
      if (result_type != operand_type &&
          (result_type == PRED || operand_type == PRED)) {
        return false;
      }
      return true;
    }
    case HloOpcode::kIota:
    case HloOpcode::kReshape:
    case HloOpcode::kTranspose:
    case HloOpcode::kParameter:
      return true;
    case HloOpcode::kConstant:
      return ShapeUtil::IsEffectiveScalar(inst.shape());
    case HloOpcode::kBroadcast:
    case HloOpcode::kDot:
    case HloOpcode::kReduce:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kMap:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kSign:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kClz:
    case HloOpcode::kMulhi:
      return false;
    default:
      if (!inst.IsElementwise()) {
        return false;
      }
      if (!HasComplexType(inst)) {
        return true;
      }
      switch (opcode) {
        case HloOpcode::kAdd:
        case HloOpcode::kComplex:
        case HloOpcode::kImag:
        case HloOpcode::kReal:
        case HloOpcode::kSubtract:
        case HloOpcode::kMultiply:
        case HloOpcode::kDivide:
        case HloOpcode::kPower:
        case HloOpcode::kAbs:
        case HloOpcode::kNegate:
        case HloOpcode::kSelect:
        case HloOpcode::kCompare:
          return true;
        default:
          return false;
      }
  }
}

}  // namespace

bool IsSupportedTilingType(PrimitiveType type) {
  if (type == PRED) {
    return true;
  }
  if (primitive_util::BitWidth(type) < 8) {
    return false;
  }
  if (primitive_util::IsF8Type(type) || primitive_util::IsF6Type(type) ||
      primitive_util::IsMXType(type)) {
    return false;
  }
  return true;
}

absl::Status VerifyTensorRanks(const HloFusionInstruction& fusion) {
  constexpr int kMaxRank = 8;
  for (const HloInstruction* instruction : fusion.fused_instructions()) {
    if (instruction->shape().dimensions().size() > kMaxRank) {
      return Internal(
          "Unsupported fusion in EmitGeneric: tensor rank too large");
    }
    for (const HloInstruction* operand : instruction->operands()) {
      if (operand->shape().dimensions().size() > kMaxRank) {
        return Internal(
            "Unsupported fusion in EmitGeneric: tensor rank too large");
      }
    }
  }
  return absl::OkStatus();
}

absl::Status IsSupportedTiledFusion(const HloFusionInstruction& fusion) {
  if (!fusion.shape().IsArray()) {
    return Internal(
        "Multi-output fusions are not supported by the tiled CPU emitter.");
  }
  for (const HloInstruction* operand : fusion.operands()) {
    if (!operand->shape().IsArray()) {
      return Internal(
          "Non-array operands are not supported by the tiled CPU emitter.");
    }
  }
  for (const HloInstruction* inst : fusion.fused_instructions()) {
    if (!IsSupportedShape(inst->shape())) {
      return Internal(
          "Instruction %s has a type, which is not supported by the "
          "tiled CPU emitter.",
          inst->ToString());
    }
    if (!IsSupportedInstruction(*inst)) {
      return Internal(
          "Instruction %s is not supported by the tiled CPU emitter.",
          inst->ToString());
    }
  }
  return absl::OkStatus();
}

}  // namespace xla::cpu
