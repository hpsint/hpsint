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

// Grains crossing the boundary of a periodic mesh are detected correctly if
// the wavefront representation is used: the particles that sit on different
// ranks across the periodic boundary have to be stitched properly.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>

#include <pf-applications/tests/periodic_grains_tester.h>

#include <iomanip>
#include <iostream>

using namespace dealii;
using namespace PeriodicGrainsTester;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  const bool is_zero_rank =
    Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
  ConditionalOStream pcout(std::cout, is_zero_rank);

  Domain domain(true);

  // A and C have two segments each, B has one
  const std::vector<Disc> discs = {{Point<dim>(0.5, 5.), 1.5, 0},
                                   {Point<dim>(5., 2.5), 1.2, 1},
                                   {Point<dim>(9.5, 8.), 1.2, 1}};

  const unsigned int n_order_parameters = 2;

  auto solution = domain.make_solution(discs, n_order_parameters);
  solution.update_ghost_values();

  TrackerSettings settings;
  settings.representation = GrainTracker::GrainRepresentation::wavefront;

  auto tracker = make_tracker(domain, settings);

  const auto [n_collisions, grains_reassigned, op_number_changed] =
    tracker.initial_setup(solution, n_order_parameters);

  pcout << "n_grains          = " << tracker.get_grains().size() << std::endl;
  pcout << "n_collisions      = " << n_collisions << std::endl;
  pcout << std::fixed << std::setprecision(2);
  for (const auto *grain : sorted_grains(tracker))
    pcout << "grain at order parameter " << grain->get_order_parameter_id()
          << ", segments = " << grain->n_segments() << std::endl;

  solution.zero_out_ghost_values();
}
