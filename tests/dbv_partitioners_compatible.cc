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

#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>

#include <pf-applications/lac/dynamic_block_vector.h>

#include <vector>

using namespace dealii;

using DBV = LinearAlgebra::distributed::DynamicBlockVector<double>;

DBV
create(const std::vector<std::shared_ptr<Utilities::MPI::Partitioner>> &parts)
{
  DBV vec(parts.size());
  for (unsigned int b = 0; b < vec.n_blocks(); ++b)
    vec.block(b).reinit(parts[b]);
  vec.collect_sizes();

  return vec;
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  std::cout << std::boolalpha;

  const auto make = [](const unsigned int size) {
    return std::make_shared<Utilities::MPI::Partitioner>(size);
  };

  const auto p10 = make(10);

  const DBV reference = create({p10, p10, p10});

  // Same partitioner object
  std::cout << "Same partitioners: "
            << reference.partitioners_are_compatible(create({p10, p10, p10}))
            << '\n';

  // Different partitioner objects with the same layout
  std::cout << "Equal layout, different objects: "
            << reference.partitioners_are_compatible(
                 create({make(10), make(10), make(10)}))
            << '\n';

  // Different layout in every block
  std::cout << "Different layout: "
            << reference.partitioners_are_compatible(
                 create({make(12), make(12), make(12)}))
            << '\n';

  // Only the last block differs
  std::cout << "Different layout in the last block: "
            << reference.partitioners_are_compatible(
                 create({p10, p10, make(12)}))
            << '\n';
}
