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

#include "xla/backends/cpu/codegen/work_dimensions_util.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status_matchers.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

using WorkDimensionsUtilTest = HloHardwareIndependentTestBase;

TEST_F(WorkDimensionsUtilTest, LoopDimensionFoldingAndSubByteAlignment) {
  const Shape f32_folded =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 5, 128}, {2, 1, 0});
  WorkDimensions dims = GetCpuWorkDimensions(f32_folded, f32_folded, 4);
  EXPECT_EQ(dims.num_work_groups.x, 4u);
  EXPECT_THAT(dims.work_tile_size.dimensions, ElementsAre(3, 128));

  const Shape s4_shape =
      ShapeUtil::MakeShapeWithDenseLayout(S4, {6, 3}, {1, 0});
  WorkDimensions s4_dims = GetCpuWorkDimensions(s4_shape, s4_shape, 2);
  EXPECT_EQ(s4_dims.num_work_groups.x, 2u);
  EXPECT_THAT(s4_dims.work_tile_size.dimensions, ElementsAre(4, 3));

  WorkDimensions s4_clamped = GetCpuWorkDimensions(
      s4_shape, s4_shape, 4, /*allow_sub_byte_multi_work_group=*/false);
  EXPECT_EQ(s4_clamped.num_work_groups.x, 1u);
  EXPECT_THAT(s4_clamped.work_tile_size.dimensions, ElementsAre(6, 3));
}

TEST_F(WorkDimensionsUtilTest, ConcatenateHeroAndWorkDimensions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> fast_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule fast_concat
    fused {
      p0 = f32[6,3]{1,0} parameter(0)
      p1 = f32[6,5]{1,0} parameter(1)
      ROOT c = f32[6,8]{1,0} concatenate(p0, p1), dimensions={1}
    }
    ENTRY main {
      p0 = f32[6,3]{1,0} parameter(0)
      p1 = f32[6,5]{1,0} parameter(1)
      ROOT f = f32[6,8]{1,0} fusion(p0, p1), kind=kLoop, calls=fused,
          backend_config={"outer_dimension_partitions":["4"]}
    }
  )hlo"));
  const auto* fast_fusion = Cast<HloFusionInstruction>(
      fast_mod->entry_computation()->root_instruction());
  ASSERT_NE(FindCpuConcatenateFusionHero(*fast_fusion), nullptr);
  WorkDimensions fast_dims = GetCpuConcatenateWorkDimensions(
      *fast_fusion, GetCpuLoopFusionSpec(*fast_fusion));
  EXPECT_EQ(fast_dims.num_work_groups.x, 4u);
  EXPECT_THAT(fast_dims.work_tile_size.dimensions, IsEmpty());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hero_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule concat_epilogue
    fused {
      p0 = f32[5,8]{1,0} parameter(0)
      p1 = f32[3,8]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      c = f32[8,8]{1,0} concatenate(p0, p1), dimensions={0}
      ROOT out = f32[8,8]{1,0} add(c, bias)
    }
    ENTRY main {
      p0 = f32[5,8]{1,0} parameter(0)
      p1 = f32[3,8]{1,0} parameter(1)
      bias = f32[8,8]{1,0} parameter(2)
      ROOT f = f32[8,8]{1,0} fusion(p0, p1, bias), kind=kLoop, calls=fused,
          backend_config={"outer_dimension_partitions":["5"]}
    }
  )hlo"));
  const auto* hero_fusion = Cast<HloFusionInstruction>(
      hero_mod->entry_computation()->root_instruction());
  const HloInstruction* hero = FindCpuConcatenateFusionHero(*hero_fusion);
  ASSERT_NE(hero, nullptr);
  EXPECT_EQ(hero->opcode(), HloOpcode::kConcatenate);
  WorkDimensions hero_dims = GetCpuConcatenateWorkDimensions(
      *hero_fusion, GetCpuLoopFusionSpec(*hero_fusion));
  EXPECT_EQ(hero_dims.num_work_groups.x, 5u);
  EXPECT_THAT(hero_dims.work_tile_size.dimensions, ElementsAre(1, 8));
}

TEST_F(WorkDimensionsUtilTest, DynamicUpdateSliceFusionAndWorkDimensions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> valid_dus_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule valid_dus
    fused {
      base = f32[16,8]{1,0} parameter(0)
      delta = f32[2,8]{1,0} parameter(1)
      idx = s32[] parameter(2)
      zero = s32[] constant(0)
      cur = f32[2,8]{1,0} dynamic-slice(base, idx, zero),
          dynamic_slice_sizes={2,8}
      upd = f32[2,8]{1,0} add(cur, delta)
      ROOT out = f32[16,8]{1,0} dynamic-update-slice(base, upd, idx, zero)
    }
    ENTRY main {
      base = f32[16,8]{1,0} parameter(0)
      delta = f32[2,8]{1,0} parameter(1)
      idx = s32[] parameter(2)
      ROOT f = f32[16,8]{1,0} fusion(base, delta, idx), kind=kLoop,
          calls=fused, backend_config={"outer_dimension_partitions":["2"]}
    }
  )hlo"));
  const auto* valid_dus = Cast<HloFusionInstruction>(
      valid_dus_mod->entry_computation()->root_instruction());
  HloFusionSpec valid_spec = GetCpuLoopFusionSpec(*valid_dus);
  EXPECT_THAT(CanEmitCpuDynamicUpdateSliceFusion(valid_spec),
              IsOkAndHolds(true));
  WorkDimensions dus_dims =
      GetCpuDynamicUpdateSliceWorkDimensions(*valid_dus, valid_spec);
  EXPECT_EQ(dus_dims.num_work_groups.x, 2u);
  EXPECT_THAT(dus_dims.work_tile_size.dimensions, ElementsAre(1, 8));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> racing_dus_mod,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule racing_dus
    fused {
      base = f32[16,8]{1,0} parameter(0)
      idx = s32[] parameter(1)
      zero = s32[] constant(0)
      sl = f32[2,8]{1,0} slice(base), slice={[0:2], [0:8]}
      ROOT out = f32[16,8]{1,0} dynamic-update-slice(base, sl, idx, zero)
    }
    ENTRY main {
      base = f32[16,8]{1,0} parameter(0)
      idx = s32[] parameter(1)
      ROOT f = f32[16,8]{1,0} fusion(base, idx), kind=kLoop, calls=fused
    }
  )hlo"));
  const auto* racing_dus = Cast<HloFusionInstruction>(
      racing_dus_mod->entry_computation()->root_instruction());
  EXPECT_THAT(
      CanEmitCpuDynamicUpdateSliceFusion(GetCpuLoopFusionSpec(*racing_dus)),
      IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla::cpu
