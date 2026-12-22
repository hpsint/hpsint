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

// Characterize BlockPreconditioner2 on the Jacobian of a small sintering
// problem for several Allen-Cahn block preconditioners: the residual left
// after one application of the preconditioner and the number of GMRES
// iterations. The output is a reference for changes to the implementation.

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

  for (const std::string type : {"InverseDiagonalMatrix", "ILU", "BlockILU"})
    {
      data.block_1 = PreconditionerData(type);

      tester.report("Allen-Cahn block " + type, data);
    }

  return 0;
}
