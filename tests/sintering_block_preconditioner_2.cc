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

#define MAX_SINTERING_GRAINS 2
#define FE_DEGREE 1
#define N_Q_POINTS_1D FE_DEGREE + 1

#include <deal.II/base/mpi.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/solver_gmres.h>

#include <pf-applications/sintering/free_energy.h>
#include <pf-applications/sintering/initial_values_debug.h>
#include <pf-applications/sintering/operator_sintering_generic.h>
#include <pf-applications/sintering/preconditioners.h>

#include <pf-applications/tests/sintering_model.h>

using namespace dealii;
using namespace Sintering;

using Number              = double;
using VectorizedArrayType = VectorizedArray<Number>;
using VectorType = LinearAlgebra::distributed::DynamicBlockVector<Number>;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  constexpr int dim = 2;

  using NonLinearOperator =
    SinteringOperatorGeneric<dim, Number, VectorizedArrayType>;

  Test::SinteringModel<dim,
                       Number,
                       VectorType,
                       VectorizedArrayType,
                       NonLinearOperator,
                       FreeEnergy<VectorizedArrayType>>
    // A large time step makes the coupling between the blocks significant
    model(false, std::make_unique<InitialValuesDebug<dim>>(), 1.);

  auto &nonlinear_operator = model.get_nonlinear_operator();
  auto &solution           = model.get_solution();

  VectorType residual;
  nonlinear_operator.initialize_dof_vector(residual);
  nonlinear_operator.evaluate_nonlinear_residual(residual, solution);

  // The model is matrix-based, so the Jacobian has to be assembled
  nonlinear_operator.initialize_system_matrix(true, false);

  VectorType rhs;
  nonlinear_operator.initialize_dof_vector(rhs);
  for (unsigned int b = 0; b < rhs.n_blocks(); ++b)
    for (unsigned int i = 0; i < rhs.block(b).locally_owned_size(); ++i)
      rhs.block(b).local_element(i) = std::sin(1. + b + 0.37 * i);

  AffineConstraints<Number> constraints;
  constraints.close();

  BlockPreconditioner2Data data;
  data.block_0 = PreconditionerData("ILU");

  for (const std::string type : {"InverseDiagonalMatrix", "ILU", "BlockILU"})
    {
      data.block_1 = PreconditionerData(type);

      BlockPreconditioner2<dim,
                           Number,
                           VectorizedArrayType,
                           SinteringOperatorGeneric>
        preconditioner(nonlinear_operator,
                       nonlinear_operator.get_data(),
                       nonlinear_operator.get_matrix_free(),
                       constraints,
                       data,
                       model.get_advection_mechanism(),
                       false);

      preconditioner.do_update();

      // Relative residual of J * P^{-1} * b = b after a single application
      VectorType z, Jz;
      nonlinear_operator.initialize_dof_vector(z);
      nonlinear_operator.initialize_dof_vector(Jz);

      preconditioner.vmult(z, rhs);
      nonlinear_operator.vmult(Jz, z);
      Jz.sadd(-1., 1., rhs);

      const double reduction = Jz.l2_norm() / rhs.l2_norm();

      // GMRES iterations to reduce the residual by 1e-8
      VectorType x;
      nonlinear_operator.initialize_dof_vector(x);

      ReductionControl        control(200, 1e-14, 1e-8);
      SolverGMRES<VectorType> solver(control,
                                     SolverGMRES<VectorType>::AdditionalData(
                                       50, /*right_preconditioning=*/true));

      std::string iterations;
      try
        {
          solver.solve(nonlinear_operator, x, rhs, preconditioner);
          iterations = std::to_string(control.last_step());
        }
      catch (const SolverControl::NoConvergence &)
        {
          iterations = "no convergence";
        }

      std::cout << "Allen-Cahn block " << type
                << ": relative residual after one application = "
                << std::scientific << std::setprecision(2) << reduction
                << std::defaultfloat << ", GMRES iterations = " << iterations
                << std::endl;
    }

  return 0;
}
