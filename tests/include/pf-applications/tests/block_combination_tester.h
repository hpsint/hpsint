// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by the hpsint authors
//
// This file is part of the hpsint library.
//
// The hpsint library is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License as published by the Free Software Foundation; either
// version 3.0 of the License, or (at your option) any later version.
// The full text of the license can be found in the file LICENSE.MD at
// the top level directory of hpsint.
//
// ---------------------------------------------------------------------

#pragma once

// Settings required by the sintering headers
#ifndef MAX_SINTERING_GRAINS
#  define MAX_SINTERING_GRAINS 2
#  define FE_DEGREE 1
#  define N_Q_POINTS_1D FE_DEGREE + 1
#endif

#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>

#include <pf-applications/sintering/free_energy.h>
#include <pf-applications/sintering/operator_sintering_generic.h>
#include <pf-applications/sintering/preconditioners.h>

namespace Test
{
  using namespace dealii;
  using namespace Sintering;

  using VectorType = LinearAlgebra::distributed::DynamicBlockVector<double>;

  // Sub-problem covering several vector blocks whose "preconditioner" divides
  // them by a factor
  class ScaleBlock : public PreconditionerBlock<double>
  {
  public:
    ScaleBlock(const double factor, const unsigned int n_covered_blocks)
      : factor(factor)
      , n_covered_blocks(n_covered_blocks)
    {}

    unsigned int
    n_blocks() const override
    {
      return n_covered_blocks;
    }

    void
    update() override
    {}

    void
    vmult(VectorType &dst, const VectorType &src) const override
    {
      AssertDimension(dst.n_blocks(), n_covered_blocks);

      for (unsigned int b = 0; b < dst.n_blocks(); ++b)
        dst.block(b).equ(1. / factor, src.block(b));
    }

    void
    clear() override
    {}

    std::size_t
    memory_consumption() const override
    {
      return 0;
    }

  private:
    const double       factor;
    const unsigned int n_covered_blocks;
  };

  // Three vector blocks split between two sub-problems: {0} and {1, 2}
  struct BlockCombinationTester
  {
    static constexpr unsigned int n_dofs = 4;

    BlockCombinationTester()
      : partitioner(std::make_shared<Utilities::MPI::Partitioner>(n_dofs))
      , factors{2., 4., 4.}
      , offsets{0, 1, 3}
      , rhs(create())
    {
      blocks.push_back(std::make_unique<ScaleBlock>(factors[0], 1));
      blocks.push_back(std::make_unique<ScaleBlock>(factors[1], 2));

      for (unsigned int b = 0; b < rhs.n_blocks(); ++b)
        for (unsigned int i = 0; i < n_dofs; ++i)
          rhs.block(b).local_element(i) = 1. + b + 0.5 * i;
    }

    VectorType
    create() const
    {
      VectorType vector(offsets.back());
      for (unsigned int b = 0; b < vector.n_blocks(); ++b)
        vector.block(b).reinit(partitioner);
      vector.collect_sizes();
      return vector;
    }

    // Apply the combination to the right-hand side
    VectorType
    apply(const BlockCombination<double> &combination) const
    {
      VectorType solution = create();
      combination.vmult(solution, rhs, blocks, offsets, timer);
      return solution;
    }

    bool
    is_rhs_divided_by(const VectorType  &vector,
                      const unsigned int b,
                      const double       factor) const
    {
      auto difference = vector.block(b);
      difference.add(-1. / factor, rhs.block(b));

      return difference.l2_norm() < 1e-12;
    }

    static bool
    are_blocks_equal(const VectorType  &a,
                     const VectorType  &b,
                     const unsigned int block)
    {
      auto difference = a.block(block);
      difference.add(-1., b.block(block));

      return difference.l2_norm() < 1e-12;
    }

    const std::shared_ptr<Utilities::MPI::Partitioner> partitioner;

    // Factor of the sub-problem covering each vector block
    const std::vector<double>       factors;
    const std::vector<unsigned int> offsets;

    BlockCombination<double>::Blocks blocks;

    VectorType rhs;

    mutable MyTimerOutput timer;
  };
} // namespace Test
