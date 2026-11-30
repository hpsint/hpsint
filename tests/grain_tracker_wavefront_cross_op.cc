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

// Two grains A and C share an order parameter and are close to each other, so
// one of them has to be moved to another order parameter. The grain B, that
// sits on the other order parameter, is not in contact with any of them but is
// close enough, so that the grain being moved must not take its order
// parameter. The wavefront representation has to take this into account in the
// same way as the spherical one does, and this requires the distances to the
// grains of the other order parameters.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>

#include <pf-applications/tests/periodic_grains_tester.h>

#include <iomanip>
#include <iostream>
#include <set>

using namespace dealii;
using namespace PeriodicGrainsTester;

void
run(const GrainTracker::GrainRepresentation representation,
    const std::string                      &label)
{
  const bool is_zero_rank =
    Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
  ConditionalOStream pcout(std::cout, is_zero_rank);

  Domain domain(false);

  /* The gap between A and C is 1.5, the gaps from B to both A and C are 1.9. */
  const std::vector<Disc> discs = {{Point<dim>(2.5, 5.), 1., 0},
                                   {Point<dim>(6., 5.), 1., 0},
                                   {Point<dim>(4.25, 8.5), 1., 1}};

  const unsigned int n_order_parameters = 3;

  auto solution = domain.make_solution(discs, n_order_parameters);
  solution.update_ghost_values();

  TrackerSettings settings;
  settings.buffer_distance_fixed    = 2.5;
  settings.max_order_parameters_num = 4;
  settings.representation           = representation;

  auto tracker = make_tracker(domain, settings);

  const auto [n_collisions, grains_reassigned, op_number_changed] =
    tracker.initial_setup(solution, n_order_parameters);

  std::set<unsigned int> order_parameters;
  for (const auto &[gid, grain] : tracker.get_grains())
    {
      (void)gid;
      order_parameters.insert(grain.get_order_parameter_id());
    }

  pcout << std::boolalpha;
  pcout << label << std::endl;
  pcout << "  n_grains                  = " << tracker.get_grains().size()
        << std::endl;
  pcout << "  n_collisions              = " << n_collisions << std::endl;
  pcout << "  grains_reassigned         = " << grains_reassigned << std::endl;
  pcout << "  n_order_parameters_in_use = " << order_parameters.size()
        << std::endl;

  solution.zero_out_ghost_values();
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  run(GrainTracker::GrainRepresentation::spherical, "spherical");
  run(GrainTracker::GrainRepresentation::wavefront, "wavefront");
}
