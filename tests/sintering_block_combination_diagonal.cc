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

// Check that DiagonalBlockCombination applies every sub-problem to the vector
// blocks it covers, and only to them.

#include <pf-applications/tests/block_combination_tester.h>

using namespace dealii;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  std::cout << std::boolalpha;

  Test::BlockCombinationTester tester;

  const auto solution =
    tester.apply(Sintering::DiagonalBlockCombination<double>());

  for (unsigned int b = 0; b < solution.n_blocks(); ++b)
    std::cout << "Vector block " << b << " is the right-hand side divided by "
              << tester.factors[b] << ": "
              << tester.is_rhs_divided_by(solution, b, tester.factors[b])
              << std::endl;

  return 0;
}
