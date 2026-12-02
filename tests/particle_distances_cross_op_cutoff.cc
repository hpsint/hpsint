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

// The distances from the particles to the particles of the other order
// parameters can be limited: the pairs that are farther from each other than
// the given cutoff are not stored.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/grid_generator.h>

#include <pf-applications/lac/dynamic_block_vector.h>

#include <pf-applications/grain_tracker/distributed_stitching.h>

#include <iomanip>
#include <iostream>
#include <limits>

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

  // 16 x 2 cells of the unit size
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::subdivided_hyper_rectangle(tria,
                                            {16, 2},
                                            Point<dim>(0., 0.),
                                            Point<dim>(16., 2.));

  DoFHandler<dim> dof_handler(tria);

  /* Order parameter 0 has particles 0 and 1 in columns 0-1 and 10-11, order
   * parameter 1 has particle 0 in columns 4-5. */
  LinearAlgebra::distributed::DynamicBlockVector<double> particle_ids(2);
  for (unsigned int b = 0; b < 2; ++b)
    {
      particle_ids.block(b).reinit(
        tria.global_active_cell_index_partitioner().lock());
      particle_ids.block(b) = invalid_particle_id;
    }

  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        const auto x     = cell->center()[0];
        const auto index = cell->global_active_cell_index();

        if (x < 2.)
          particle_ids.block(0)[index] = 0;
        else if (x > 10. && x < 12.)
          particle_ids.block(0)[index] = 1;
        else if (x > 4. && x < 6.)
          particle_ids.block(1)[index] = 0;
      }

  for (const double cutoff : {std::numeric_limits<double>::max(), 4.})
    {
      pcout << (cutoff < 1e10 ? "cutoff 4" : "no cutoff") << std::endl;

      for (unsigned int op = 0; op < 2; ++op)
        {
          CrossOpDistances cross;
          estimate_particle_distances(particle_ids.block(op),
                                      dof_handler,
                                      invalid_particle_id,
                                      nullptr,
                                      static_cast<DataOut<dim> *>(nullptr),
                                      &particle_ids,
                                      op,
                                      &cross,
                                      cutoff);

          pcout << "order parameter " << op << std::endl;
          for (const auto &[key, dist] : cross)
            pcout << "  cross: (" << key.first.first << ", " << key.first.second
                  << ") - (" << key.second.first << ", " << key.second.second
                  << ") = " << dist << std::endl;
        }
    }
}
