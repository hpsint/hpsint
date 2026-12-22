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

// Compare the block structures of BlockPreconditioner2 (diagonal, lower,
// upper, symmetric_gs) on the Jacobian of a small sintering problem: the
// residual left after one application of the preconditioner and the number
// of GMRES iterations. Sweeps with off-diagonal couplings are expected to
// reduce both with respect to the block-diagonal variant.

#include <pf-applications/tests/block_preconditioner_2_tester.h>

using namespace dealii;
using namespace Sintering;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  Test::BlockPreconditioner2Tester tester;

  BlockPreconditioner2Data data;
  data.block_0 = PreconditionerData("ILU");
  data.block_1 = PreconditionerData("ILU");

  for (const std::string structure :
       {"diagonal", "lower", "upper", "symmetric_gs"})
    {
      data.structure = structure;

      tester.report(structure, data);
    }

  return 0;
}
