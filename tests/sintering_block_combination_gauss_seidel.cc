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

// Check GaussSeidelBlockCombination on a block lower triangular system with
// exact sub-problems: only the sweeps that follow the coupling solve it
// exactly, the others get the vector blocks they visit last right only.

#include <pf-applications/tests/block_combination_tester.h>

using namespace dealii;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  std::cout << std::boolalpha;

  Test::BlockCombinationTester tester;

  // The diagonal blocks are the factors of the sub-problems, the vector blocks
  // of the second sub-problem are coupled to the first one
  const double coupling = 3.;

  const auto apply_system = [&](Test::VectorType       &dst,
                                const Test::VectorType &src) {
    for (unsigned int i = 0; i < tester.n_dofs; ++i)
      {
        const double x0 = src.block(0).local_element(i);

        dst.block(0).local_element(i) = tester.factors[0] * x0;
        for (unsigned int b = 1; b < src.n_blocks(); ++b)
          dst.block(b).local_element(i) =
            coupling * x0 + tester.factors[b] * src.block(b).local_element(i);
      }
  };

  // Exact solution by forward substitution
  auto exact = tester.create();
  for (unsigned int i = 0; i < tester.n_dofs; ++i)
    {
      const double x0 =
        tester.rhs.block(0).local_element(i) / tester.factors[0];

      exact.block(0).local_element(i) = x0;
      for (unsigned int b = 1; b < exact.n_blocks(); ++b)
        exact.block(b).local_element(i) =
          (tester.rhs.block(b).local_element(i) - coupling * x0) /
          tester.factors[b];
    }

  const auto check = [&](const std::string               &label,
                         const std::vector<unsigned int> &order,
                         const bool                       symmetric) {
    const auto solution =
      tester.apply(Sintering::GaussSeidelBlockCombination<double>(apply_system,
                                                                  order,
                                                                  symmetric));

    for (unsigned int b = 0; b < solution.n_blocks(); ++b)
      std::cout << label << ": vector block " << b << " is the exact solution: "
                << tester.are_blocks_equal(solution, exact, b) << std::endl;
  };

  check("Forward sweep", {0, 1}, false);
  check("Backward sweep", {1, 0}, false);
  check("Symmetric sweep", {0, 1}, true);

  return 0;
}
