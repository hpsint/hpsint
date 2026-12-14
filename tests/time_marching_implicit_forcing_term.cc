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

// Check that the linear tolerance requested by NOX (forcing term) reaches the
// linear solver in TimeMarchingImplicit: LinearRelativeTolerance for the
// "Constant" method and values in the configured range for Eisenstat-Walker.

#include <deal.II/base/mpi.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <pf-applications/base/timer.h>

#include <pf-applications/lac/dynamic_block_vector.h>
#include <pf-applications/lac/preconditioners.h>
#include <pf-applications/lac/residual_wrapper.h>
#include <pf-applications/lac/solvers_nonlinear_parameters.h>

#include <pf-applications/time_integration/time_marching.h>

using namespace dealii;

using Number     = double;
using VectorType = LinearAlgebra::distributed::DynamicBlockVector<Number>;

// Diagonal system: F_i(u) = u_i^3 + u_i - rhs_i
class CubicOperator
{
public:
  using value_type      = Number;
  using vector_type     = LinearAlgebra::distributed::Vector<Number>;
  using VectorType      = vector_type;
  using BlockVectorType = ::VectorType;

  static constexpr unsigned int n_blocks = 2;
  static constexpr unsigned int n_dofs   = 3;

  CubicOperator()
    : partitioner(std::make_shared<Utilities::MPI::Partitioner>(n_dofs))
  {}

  void
  vmult(BlockVectorType &dst, const BlockVectorType &src) const
  {
    for (unsigned int b = 0; b < n_blocks; ++b)
      for (unsigned int i = 0; i < n_dofs; ++i)
        dst.block(b)[i] = (3. * linearization_point.block(b)[i] *
                             linearization_point.block(b)[i] +
                           1.) *
                          src.block(b)[i];
  }

  void
  vmult(VectorType &, const VectorType &) const
  {
    AssertThrow(false, ExcNotImplemented());
  }

  template <int with_time_derivative>
  void
  evaluate_nonlinear_residual(
    BlockVectorType       &dst,
    const BlockVectorType &src,
    const std::function<void(const unsigned int, const unsigned int)> = {},
    const std::function<void(const unsigned int, const unsigned int)> = {})
    const
  {
    for (unsigned int b = 0; b < n_blocks; ++b)
      for (unsigned int i = 0; i < n_dofs; ++i)
        dst.block(b)[i] = src.block(b)[i] * src.block(b)[i] * src.block(b)[i] +
                          src.block(b)[i] - (2. + b + i);
  }

  void
  set_linearization_point(const BlockVectorType &point)
  {
    linearization_point = point;
  }

  void
  initialize_dof_vector(BlockVectorType &vector) const
  {
    vector.reinit(n_blocks);
    for (unsigned int b = 0; b < n_blocks; ++b)
      vector.block(b).reinit(n_dofs);
    vector.collect_sizes();
  }

  // Interface required by the unused direct solver and FDM branches
  void
  do_update()
  {}

  void
  initialize_system_matrix(const bool, const bool)
  {}

  void
  initialize_block_system_matrix(const bool)
  {}

  TrilinosWrappers::SparseMatrix &
  get_system_matrix()
  {
    return system_matrix;
  }

  const TrilinosWrappers::SparseMatrix &
  get_system_matrix() const
  {
    return system_matrix;
  }

  std::shared_ptr<const Utilities::MPI::Partitioner>
  get_system_partitioner() const
  {
    return partitioner;
  }

  const DynamicSparsityPattern &
  get_sparsity_pattern() const
  {
    return sparsity_pattern;
  }

private:
  BlockVectorType                                    linearization_point;
  TrilinosWrappers::SparseMatrix                     system_matrix;
  DynamicSparsityPattern                             sparsity_pattern;
  std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
};

// Stream that stores everything written to it
struct CapturingStream : public std::ostringstream
{
  bool
  is_active() const
  {
    return true;
  }
};

std::vector<double>
run(const NonLinearSolvers::NonLinearData &params,
    double                                &residual_norm,
    unsigned int                          &n_linear_iterations)
{
  CubicOperator nonlinear_operator;

  NonLinearSolvers::ResidualWrapperDirect<Number, CubicOperator, false>
    residual_wrapper(nonlinear_operator);

  Preconditioners::Identity<CubicOperator> preconditioner;

  DoFHandler<1>             dof_handler;
  AffineConstraints<Number> constraints;
  constraints.close();

  NonLinearSolvers::NewtonSolverSolverControl statistics(params.nl_max_iter,
                                                         params.nl_abs_tol,
                                                         params.nl_rel_tol);

  MyTimerOutput   timer(std::cout);
  CapturingStream stream;

  TimeIntegration::
    TimeMarchingImplicit<1, VectorType, CubicOperator, CapturingStream>
      marching(
        nonlinear_operator,
        preconditioner,
        residual_wrapper,
        dof_handler,
        constraints,
        params,
        statistics,
        timer,
        stream,
        [](const VectorType &) {},
        [&](const VectorType &u) {
          nonlinear_operator.set_linearization_point(u);
        },
        []() {
          return std::vector<
            std::tuple<std::string, unsigned int, unsigned int>>();
        },
        false);

  VectorType solution;
  nonlinear_operator.initialize_dof_vector(solution);

  marching.make_step(solution);

  VectorType residual;
  nonlinear_operator.initialize_dof_vector(residual);
  residual_wrapper.evaluate_nonlinear_residual(residual, solution);
  residual_norm       = residual.l2_norm();
  n_linear_iterations = statistics.n_linear_iterations();

  // Collect tolerances reported by the linear solve
  std::vector<double> tolerances;

  const std::string  key = " - l_rel_tol: ";
  std::istringstream lines(stream.str());
  for (std::string line; std::getline(lines, line);)
    {
      const auto pos = line.find(key);
      if (pos != std::string::npos)
        tolerances.push_back(std::stod(line.substr(pos + key.size())));
    }

  return tolerances;
}

void
print_details(const std::vector<double> &tolerances,
              const unsigned int         n_linear_iterations)
{
  std::cout << "  linear tolerances per Newton iteration:";
  std::cout << std::scientific << std::setprecision(2);
  for (const auto tol : tolerances)
    std::cout << " " << tol;
  std::cout << std::defaultfloat << std::endl;
  std::cout << "  total linear iterations: " << n_linear_iterations
            << std::endl;
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  NonLinearSolvers::NonLinearData params;
  params.nonlinear_solver_type = "NOX";
  params.l_solver              = "GMRES";
  params.l_abs_tol             = 1e-14;
  params.l_rel_tol             = 1e-3;
  params.nl_max_iter           = 50;
  params.nl_abs_tol            = 1e-10;
  params.nl_rel_tol            = 1e-10;
  params.verbosity             = 2;

  auto &nox = params.nox_data;

  nox.forcing_term_initial_tolerance = 1e-1;
  nox.forcing_term_minimum_tolerance = 1e-6;
  nox.forcing_term_maximum_tolerance = 1e-1;

  // Slack for 6 significant digits in the printed values
  const double slack = 1. + 1e-5;

  {
    nox.forcing_term_method = "Constant";

    double       residual_norm = 1.;
    unsigned int n_linear      = 0;
    const auto   tolerances    = run(params, residual_norm, n_linear);

    bool all_equal = true;
    for (const auto tol : tolerances)
      all_equal &= std::abs(tol - params.l_rel_tol) < 1e-12;

    std::cout << "Constant: converged = " << (residual_norm < 1e-8)
              << ", n_solves > 0 = " << !tolerances.empty()
              << ", all tolerances == LinearRelativeTolerance = " << all_equal
              << std::endl;
    print_details(tolerances, n_linear);
  }

  for (const std::string method : {"Type 1", "Type 2"})
    {
      nox.forcing_term_method = method;

      double       residual_norm = 1.;
      unsigned int n_linear      = 0;
      const auto   tolerances    = run(params, residual_norm, n_linear);

      bool in_range = true;
      for (const auto tol : tolerances)
        in_range &= tol >= nox.forcing_term_minimum_tolerance / slack &&
                    tol <= nox.forcing_term_maximum_tolerance * slack;

      std::cout << method << ": converged = " << (residual_norm < 1e-8)
                << ", n_solves > 0 = " << !tolerances.empty()
                << ", first tolerance == initial = "
                << (!tolerances.empty() &&
                    std::abs(tolerances.front() -
                             nox.forcing_term_initial_tolerance) < 1e-12)
                << ", all tolerances in [min, max] = " << in_range << std::endl;
      print_details(tolerances, n_linear);
    }

  return 0;
}
