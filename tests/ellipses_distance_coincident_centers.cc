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

// Concentric ellipses, e.g. a grain enclosed by another one, overlap and the
// distance between them is zero.

#include <pf-applications/grain_tracker/ellipsoid.h>

#include <iomanip>
#include <iostream>

int
main()
{
  constexpr unsigned int dim = 2;

  using Number = double;

  using namespace dealii;
  using namespace GrainTracker;

  std::array<Point<dim>, dim> axes;
  for (unsigned int d = 0; d < dim; ++d)
    axes[d][d] = 1;

  const Ellipsoid<dim, Number> e1(Point<dim>(2., 3.), {{2., 3.}}, axes);
  const Ellipsoid<dim, Number> e2(Point<dim>(2., 3.), {{1., 0.5}}, axes);

  const auto [dist, iter, status] = distance(e1, e2);

  std::cout << std::setprecision(15);
  std::cout << "dist      = " << dist << std::endl;
  std::cout << "n_iter    = " << iter << std::endl;
  std::cout << "converged = " << std::boolalpha << status << std::endl;
}
