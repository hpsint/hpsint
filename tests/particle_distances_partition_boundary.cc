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

// The distances between the particles must not depend on the partitioning:
// the wavefronts of two particles that meet exactly on the boundary between
// two ranks have to be detected as well. The domain is split into 4 quadrants
// and the particles are arranged in pairs separated by a gap of 2 cells, so
// that
//   0 - 1 meet on the vertical line between the lower quadrants,
//   2 - 3 meet on the horizontal line between the left quadrants,
//   4 - 5 meet inside the upper right quadrant (control pair),
//   6 - 7 are large blocks that touch each other on the vertical line between
//         the upper quadrants, so that the touching cells are inside of them.
// All the pairs have to be found at the same distance on any number of ranks.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <pf-applications/grain_tracker/distributed_stitching.h>

#include <iomanip>
#include <iostream>

using namespace dealii;
using namespace GrainTracker;

constexpr int    dim                 = 2;
constexpr double invalid_particle_id = -1.0;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  ConditionalOStream pcout(std::cout,
                           Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) ==
                             0);
  pcout << std::fixed << std::setprecision(4);

  // 32 x 32 cells of the size 0.5, the quadrants are split at 8
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::subdivided_hyper_rectangle(tria,
                                            {2, 2},
                                            Point<dim>(0., 0.),
                                            Point<dim>(16., 16.));
  tria.refine_global(4);

  DoFHandler<dim> dof_handler(tria);

  LinearAlgebra::distributed::Vector<double> particle_ids;
  particle_ids.reinit(tria.global_active_cell_index_partitioner().lock());
  particle_ids = invalid_particle_id;

  const auto inside = [](const double v, const double from, const double to) {
    return v > from && v < to;
  };

  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        const auto x     = cell->center()[0];
        const auto y     = cell->center()[1];
        const auto index = cell->global_active_cell_index();

        if (inside(y, 1.5, 3.5) && inside(x, 6.5, 7.5))
          particle_ids[index] = 0;
        else if (inside(y, 1.5, 3.5) && inside(x, 8.5, 9.5))
          particle_ids[index] = 1;
        else if (inside(x, 1.5, 2.5) && inside(y, 6.5, 7.5))
          particle_ids[index] = 2;
        else if (inside(x, 1.5, 2.5) && inside(y, 8.5, 9.5))
          particle_ids[index] = 3;
        else if (inside(x, 12., 13.) && inside(y, 10., 11.))
          particle_ids[index] = 4;
        else if (inside(x, 12., 13.) && inside(y, 12., 13.))
          particle_ids[index] = 5;
        else if (inside(x, 6.5, 8.) && inside(y, 10., 11.5))
          particle_ids[index] = 6;
        else if (inside(x, 8., 9.5) && inside(y, 10., 11.5))
          particle_ids[index] = 7;
      }

  const auto distances =
    estimate_particle_distances(particle_ids, dof_handler, invalid_particle_id);

  // Only the close pairs are of interest here
  pcout << "pairs of particles closer than 1.5" << std::endl;
  for (const auto &[key, dist] : distances)
    if (dist < 1.5)
      pcout << "  distance from " << key.first << " to " << key.second << " = "
            << dist << std::endl;
}
