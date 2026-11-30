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

#include "xla/codegen/hlo_fusion_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <utility>

#include "absl/container/inlined_vector.h"
#include "absl/status/status_matchers.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Optional;

HloFusionSpec MakeRootFusionSpec(const HloInstruction& fusion) {
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(&fusion);
  absl::InlinedVector<HloInstructionAdaptor, 2> roots = adaptor->GetRoots();
  absl::InlinedVector<HloInstructionAdaptor, 2> heroes = roots;
  return HloFusionSpec(std::move(adaptor), std::move(roots), std::move(heroes));
}

using HloFusionUtilsTest = HloHardwareIndependentTestBase;

TEST_F(HloFusionUtilsTest, FastCpuConcatenateCopyAndOuterDim) {
  // Fast copy supported when concatenating along minor dim with matching
  // parameter layouts; outer dim is the most major physical dimension (dim 0).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> minor_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_minor
    fused {
      p0 = f32[8,3]{1,0} parameter(0)
      p1 = f32[8,5]{1,0} parameter(1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[8,3]{1,0} parameter(0)
      p1 = f32[8,5]{1,0} parameter(1)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* minor_fusion =
      minor_mod->entry_computation()->root_instruction();
  HloFusionSpec minor_spec = MakeRootFusionSpec(*minor_fusion);
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(minor_spec));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*minor_fusion->fused_expression_root()),
      Optional(8));
  EXPECT_THAT(GetConcatenateIndexingShape(minor_spec).dimensions(),
              ElementsAre(8, 5));

  // Concatenating along the most major physical dimension still uses fast copy,
  // but has no outer dimension to partition across workgroups.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> major_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_major
    fused {
      p0 = f32[3,8]{1,0} parameter(0)
      p1 = f32[5,8]{1,0} parameter(1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={0}
    }
    ENTRY main {
      p0 = f32[3,8]{1,0} parameter(0)
      p1 = f32[5,8]{1,0} parameter(1)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* major_fusion =
      major_mod->entry_computation()->root_instruction();
  HloFusionSpec major_spec = MakeRootFusionSpec(*major_fusion);
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(major_spec));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*major_fusion->fused_expression_root()),
      Eq(std::nullopt));

  // Column major layout {0,1}: dim 1 is the most major physical dimension.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> col_major_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat_col_major
    fused {
      p0 = f32[3,12]{0,1} parameter(0)
      p1 = f32[5,12]{0,1} parameter(1)
      ROOT c = f32[8,12]{0,1} concatenate(p0, p1), dimensions={0}
    }
    ENTRY main {
      p0 = f32[3,12]{0,1} parameter(0)
      p1 = f32[5,12]{0,1} parameter(1)
      ROOT f = f32[8,12]{0,1} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  const HloInstruction* col_fusion =
      col_major_mod->entry_computation()->root_instruction();
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(*col_fusion)));
  EXPECT_THAT(
      GetFastCpuConcatenateOuterDimSize(*col_fusion->fused_expression_root()),
      Optional(12));

  // Packed sub byte element types, mismatched operand layouts, and non
  // parameter operands are rejected.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sub_byte_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule sub_byte_concat
    fused {
      p0 = s4[8,4]{1,0} parameter(0)
      p1 = s4[8,4]{1,0} parameter(1)
      ROOT c = s4[8,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = s4[8,4]{1,0} parameter(0)
      p1 = s4[8,4]{1,0} parameter(1)
      ROOT f = s4[8,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused
    }
  )hlo"));
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(MakeRootFusionSpec(
      *sub_byte_mod->entry_computation()->root_instruction())));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> layout_mismatch_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule mismatched_layout_concat
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{0,1} parameter(1)
      neg = f32[8,4]{0,1} negate(p1)
      ROOT c = f32[8,8]{1,0} concatenate(p0, neg), dimensions={1}
    }
  )hlo"));
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(
      *layout_mismatch_mod->entry_computation()->root_instruction(),
      /*require_parameter_operands=*/false));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> standalone_ok_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule standalone_concat
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      neg = f32[8,4]{1,0} negate(p0)
      ROOT c = f32[8,8]{1,0} concatenate(p0, neg), dimensions={1}
    }
  )hlo"));
  const HloInstruction* standalone_concat =
      standalone_ok_mod->entry_computation()->root_instruction();
  EXPECT_FALSE(CanEmitFastCpuConcatenateCopy(
      *standalone_concat, /*require_parameter_operands=*/true));
  EXPECT_TRUE(CanEmitFastCpuConcatenateCopy(
      *standalone_concat, /*require_parameter_operands=*/false));
}

TEST_F(HloFusionUtilsTest, FindHeroAndDusPredicates) {
  // Multi operand elementwise epilogue still resolves the unique concatenate
  // hero, while a second non elementwise user disqualifies it.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hero_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule concat_binary_epilogue
    fused {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={1}
      ROOT sum = f32[8,8]{1,0} add(c, bias)
    }
    ENTRY main {
      p0 = f32[8,4]{1,0} parameter(0)
      p1 = f32[8,4]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1, bias), kind=kLoop, calls=fused
    }
  )hlo"));
  std::unique_ptr<HloFusionAdaptor> hero_adaptor =
      HloFusionAdaptor::ForInstruction(
          hero_mod->entry_computation()->root_instruction());
  std::optional<HloInstructionAdaptor> found =
      FindHero(hero_adaptor->GetRoots().front(), [](const HloInstruction& n) {
        return n.opcode() == HloOpcode::kConcatenate;
      });
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(found->opcode(), HloOpcode::kConcatenate);

  // DUS indexing shape returns the update shape when CanEmitFusedDUS succeeds.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> dus_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule dus_fusion
    fused {
      base = f32[16,8]{1,0} parameter(0)
      upd = f32[2,4]{1,0} parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      ROOT d = f32[16,8]{1,0} dynamic-update-slice(base, upd, i0, i1)
    }
    ENTRY main {
      base = f32[16,8]{1,0} parameter(0)
      upd = f32[2,4]{1,0} parameter(1)
      i0 = s32[] parameter(2)
      i1 = s32[] parameter(3)
      ROOT f = f32[16,8]{1,0} fusion(base, upd, i0, i1), kind=kLoop, calls=fused
    }
  )hlo"));
  HloFusionSpec dus_spec =
      MakeRootFusionSpec(*dus_mod->entry_computation()->root_instruction());
  EXPECT_TRUE(IsDynamicUpdateSliceFusion(dus_spec));
  EXPECT_THAT(CanEmitFusedDynamicUpdateSlice(dus_spec.fusion()),
              IsOkAndHolds(true));
  EXPECT_THAT(GetDynamicUpdateSliceIndexingShape(dus_spec).dimensions(),
              ElementsAre(2, 4));
}

}  // namespace
}  // namespace xla
