// ---------------------------------------------------------------------
//
// Copyright (C) 2023 - 2026 by the hpsint authors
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

#pragma once

#include <pf-applications/lac/dynamic_block_vector.h>
#include <pf-applications/lac/preconditioners.h>

#include <pf-applications/sintering/operator_sintering_data.h>
#include <pf-applications/sintering/preconditioner_parameters.h>

#include <pf-applications/structural/stvenantkirchhoff.h>

#include <algorithm>
#include <functional>

namespace Sintering
{
  using namespace dealii;
  template <int dim,
            typename Number,
            typename VectorizedArrayType,
            template <int dim_, typename Number_, typename VectorizedArrayType_>
            typename NonLinearOperator>
  class OperatorCahnHilliard
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          OperatorCahnHilliard<dim,
                                               Number,
                                               VectorizedArrayType,
                                               NonLinearOperator>>
  {
  public:
    OperatorCahnHilliard(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const SinteringOperatorData<dim, VectorizedArrayType> &data,
      const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection)
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     OperatorCahnHilliard<dim,
                                          Number,
                                          VectorizedArrayType,
                                          NonLinearOperator>>(
          matrix_free,
          constraints,
          0,
          "cahn_hilliard_op")
      , nonlinear_operator(nonlinear_operator)
      , data(data)
      , advection(advection)
    {}

    unsigned int
    n_components() const override
    {
      return 2;
    }

    unsigned int
    n_grains() const
    {
      return data.n_grains();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int)
    {
      return 2;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_grains != -1);
      const unsigned int cell = phi.get_current_cell_index();

      const auto &free_energy = nonlinear_operator.get_free_energy();
      const auto &mobility    = data.get_mobility();
      const auto &kappa_c     = data.kappa_c;
      const auto  weight      = this->data.time_data.get_primary_weight();
      const auto  weight_alg  = this->data.time_data.get_algebraic_weight();

      // TODO: 1) allow std::array again and 2) allocate less often in the
      // case of std::vector
      std::array<VectorizedArrayType, n_grains>                 etas;
      std::array<Tensor<1, dim, VectorizedArrayType>, n_grains> etas_grad;

      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
        advection_data(cell, this->advection, this->data);

      const SinteringNonLinearData<dim, VectorizedArrayType> nonlinear_data{
        data.get_nonlinear_values()[cell],
        data.get_nonlinear_gradients()[cell]};

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          const auto &val  = nonlinear_data.values[q];
          const auto &grad = nonlinear_data.gradients[q];

          const auto &c       = val[0];
          const auto &c_grad  = grad[0];
          const auto &mu_grad = grad[1];

          for (unsigned int ig = 0; ig < etas.size(); ++ig)
            {
              etas[ig] = val[2 + ig];

              if (SinteringOperatorData<dim, VectorizedArrayType>::
                    use_tensorial_mobility)
                etas_grad[ig] = grad[2 + ig];
            }

          typename FECellIntegratorType::value_type    value_result;
          typename FECellIntegratorType::gradient_type gradient_result;

#if true
          const auto free_energy_eval =
            free_energy.template eval<EnergySecond, n_grains>(val);

          // CH with all terms
          value_result[0] = phi.get_value(q)[0] * weight;
          value_result[1] = phi.get_value(q)[1] * weight_alg -
                            free_energy_eval.d2f_dc2() * phi.get_value(q)[0];

          gradient_result[0] =
            mobility.apply_M(
              c, etas, etas.size(), c_grad, etas_grad, phi.get_gradient(q)[1]) +
            mobility.dM_dc(c, etas, c_grad, etas_grad) * mu_grad *
              phi.get_value(q)[0] +
            mobility.dM_dgrad_c(c, c_grad, mu_grad) * phi.get_gradient(q)[0];
          gradient_result[1] = -kappa_c * phi.get_gradient(q)[0];
#else
          // CH with the terms as considered in BlockPreconditioner3CHData
          value_result[0] = phi.get_value(q)[0] * weight;
          value_result[1] = phi.get_value(q)[1] * weight_alg;

          gradient_result[0] = mobility.apply_M(
            c, etas, etas.size(), c_grad, etas_grad, phi.get_gradient(q)[1]);
          gradient_result[1] = -kappa_c * phi.get_gradient(q)[0];
#endif

          if (this->advection.enabled())
            nonlinear_operator.precondition_advection_ch(cell,
                                                         q,
                                                         advection_data,
                                                         nonlinear_data,
                                                         phi,
                                                         value_result,
                                                         gradient_result);

          phi.submit_value(value_result, q);
          phi.submit_gradient(gradient_result, q);
        }
    }

  private:
    const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                          &nonlinear_operator;
    const SinteringOperatorData<dim, VectorizedArrayType> &data;
    const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection;
  };

  template <int dim, typename Number, typename VectorizedArrayType>
  class OperatorSolid
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          OperatorSolid<dim, Number, VectorizedArrayType>>
  {
  public:
    OperatorSolid(
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const SinteringOperatorData<dim, VectorizedArrayType> &data,
      const std::array<std::vector<unsigned int>, dim>
                                         &displ_constraints_indices,
      const double                        E  = 1.0,
      const double                        nu = 0.25,
      const Structural::MaterialPlaneType plane_type =
        Structural::MaterialPlaneType::none,
      const double c_min = 0.1)
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     OperatorSolid<dim, Number, VectorizedArrayType>>(
          matrix_free,
          constraints,
          0,
          "solid_op")
      , data(data)
      , displ_constraints_indices(displ_constraints_indices)
      , material(E, nu, plane_type)
      , c_min(c_min)
    {}

    unsigned int
    n_components() const override
    {
      return dim;
    }

    unsigned int
    n_grains() const
    {
      return data.n_grains();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int)
    {
      return dim;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_grains != -1);
      const unsigned int cell = phi.get_current_cell_index();

      const auto &nonlinear_values = data.get_nonlinear_values();

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          const auto &val = nonlinear_values[cell][q];

          const auto &c = val[0];

          const auto S = this->get_stress(phi.get_gradient(q), c);

          phi.submit_value({}, q);
          phi.submit_gradient(S, q);
        }
    }

    void
    post_system_matrix_compute() const override
    {
      const auto &partitioner = this->matrix_free.get_vector_partitioner();

      for (unsigned int d = 0; d < dim; ++d)
        for (const unsigned int index : displ_constraints_indices[d])
          {
            const auto global_index = partitioner->local_to_global(index);

            const unsigned int matrix_index = dim * global_index + d;

            this->system_matrix.clear_row(matrix_index, 1.0);
          }
    }

    Tensor<2, dim, VectorizedArrayType>
    get_stress(const Tensor<2, dim, VectorizedArrayType> &H,
               const VectorizedArrayType                 &c) const
    {
      const auto cl = compare_and_apply_mask<SIMDComparison::less_than>(
        c, VectorizedArrayType(c_min), VectorizedArrayType(c_min), c);

      return cl * material.get_S(H);
    }

  private:
    const SinteringOperatorData<dim, VectorizedArrayType> &data;
    const std::array<std::vector<unsigned int>, dim> &displ_constraints_indices;

    const Structural::StVenantKirchhoff<dim, Number, VectorizedArrayType>
      material;

    const double c_min;
  };



  template <int dim,
            typename Number,
            typename VectorizedArrayType,
            template <int dim_, typename Number_, typename VectorizedArrayType_>
            typename NonLinearOperator>
  class OperatorAllenCahn
    : public OperatorBase<
        dim,
        Number,
        VectorizedArrayType,
        OperatorAllenCahn<dim, Number, VectorizedArrayType, NonLinearOperator>>
  {
  public:
    OperatorAllenCahn(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const SinteringOperatorData<dim, VectorizedArrayType> &data,
      const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection)
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     OperatorAllenCahn<dim,
                                       Number,
                                       VectorizedArrayType,
                                       NonLinearOperator>>(matrix_free,
                                                           constraints,
                                                           0,
                                                           "allen_cahn_op")
      , nonlinear_operator(nonlinear_operator)
      , data(data)
      , advection(advection)
    {}

    unsigned int
    n_components() const override
    {
      return data.n_grains();
    }

    unsigned int
    n_grains() const
    {
      return data.n_grains();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int n_grains)
    {
      return n_grains;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_comp == n_grains);

      if constexpr (n_comp > 1)
        {
          const unsigned int cell = phi.get_current_cell_index();

          const auto &free_energy = nonlinear_operator.get_free_energy();
          const auto &L           = data.get_mobility().Lgb();
          const auto &kappa_p     = data.kappa_p;
          const auto  weight      = this->data.time_data.get_primary_weight();

          const AdvectionVelocityData<dim, Number, VectorizedArrayType>
            advection_data(cell, this->advection, this->data);

          const SinteringNonLinearData<dim, VectorizedArrayType> nonlinear_data{
            data.get_nonlinear_values()[cell],
            data.get_nonlinear_gradients()[cell]};

          for (unsigned int q = 0; q < phi.n_q_points; ++q)
            {
              const auto &val = nonlinear_data.values[q];

              const auto free_energy_eval =
                free_energy.template eval<EnergySecond, n_grains>(val);

              typename FECellIntegratorType::value_type    value_result;
              typename FECellIntegratorType::gradient_type gradient_result;

              for (unsigned int ig = 0; ig < n_grains; ++ig)
                {
                  value_result[ig] =
                    phi.get_value(q)[ig] * weight +
                    L * free_energy_eval.d2f_detai2(val[2 + ig]) *
                      phi.get_value(q)[ig];

                  gradient_result[ig] = L * kappa_p * phi.get_gradient(q)[ig];

                  for (unsigned int jg = 0; jg < n_grains; ++jg)
                    {
                      if (ig != jg)
                        {
                          value_result[ig] +=
                            L *
                            free_energy_eval.d2f_detaidetaj(val[2 + ig],
                                                            val[2 + jg]) *
                            phi.get_value(q)[jg];
                        }
                    }
                }

              if (this->advection.enabled())
                nonlinear_operator.precondition_advection_ac(cell,
                                                             q,
                                                             advection_data,
                                                             nonlinear_data,
                                                             phi,
                                                             value_result,
                                                             gradient_result);

              phi.submit_value(value_result, q);
              phi.submit_gradient(gradient_result, q);
            }
        }
      else
        {
          AssertThrow(false, ExcNotImplemented());
          (void)phi;
        }
    }

  private:
    const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                          &nonlinear_operator;
    const SinteringOperatorData<dim, VectorizedArrayType> &data;
    const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection;
  };



  template <int dim,
            typename Number,
            typename VectorizedArrayType,
            template <int dim_, typename Number_, typename VectorizedArrayType_>
            typename NonLinearOperator>
  class OperatorAllenCahnBlocked
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          OperatorAllenCahnBlocked<dim,
                                                   Number,
                                                   VectorizedArrayType,
                                                   NonLinearOperator>>
  {
  public:
    OperatorAllenCahnBlocked(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const SinteringOperatorData<dim, VectorizedArrayType> &data,
      const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection,
      const std::string free_energy_approximation_string = "all")
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     OperatorAllenCahnBlocked<dim,
                                              Number,
                                              VectorizedArrayType,
                                              NonLinearOperator>>(
          matrix_free,
          constraints,
          0,
          "allen_cahn_op_blocked")
      , nonlinear_operator(nonlinear_operator)
      , data(data)
      , advection(advection)
      , free_energy_approximation(to_value(free_energy_approximation_string))
      , single_block(free_energy_approximation > 0)
    {}

    static unsigned int
    to_value(const std::string label)
    {
      if (label == "all")
        return 0;
      if (label == "const")
        return 1;
      if (label == "max")
        return 2;
      if (label == "avg")
        return 3;

      AssertThrow(false, ExcNotImplemented());

      return numbers::invalid_unsigned_int;
    }

    unsigned int
    n_components() const override
    {
      return data.n_grains();
    }

    virtual unsigned int
    n_unique_components() const override
    {
      return single_block ? 1 : n_components();
    }

    unsigned int
    n_grains() const
    {
      return data.n_grains();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int n_grains)
    {
      return n_grains;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_comp == n_grains);

      if constexpr (n_comp > 1)
        {
          const unsigned int cell = phi.get_current_cell_index();

          const auto &free_energy = nonlinear_operator.get_free_energy();
          const auto &L           = data.get_mobility().Lgb();
          const auto &kappa_p     = data.kappa_p;
          const auto  weight      = data.time_data.get_primary_weight();

          const AdvectionVelocityData<dim, Number, VectorizedArrayType>
            advection_data(cell, this->advection, this->data);

          const SinteringNonLinearData<dim, VectorizedArrayType> nonlinear_data{
            data.get_nonlinear_values()[cell],
            data.get_nonlinear_gradients()[cell]};

          for (unsigned int q = 0; q < phi.n_q_points; ++q)
            {
              const auto &val = nonlinear_data.values[q];

              const auto free_energy_eval =
                free_energy.template eval<EnergySecond, n_grains>(val);

              typename FECellIntegratorType::value_type    value_result;
              typename FECellIntegratorType::gradient_type gradient_result;

              for (unsigned int ig = 0; ig < n_grains; ++ig)
                {
                  value_result[ig] =
                    phi.get_value(q)[ig] * weight +
                    L * free_energy_eval.d2f_detai2(val[2 + ig]) *
                      phi.get_value(q)[ig];

                  gradient_result[ig] = L * kappa_p * phi.get_gradient(q)[ig];
                }

              if (this->advection.enabled())
                nonlinear_operator.precondition_advection_ac(cell,
                                                             q,
                                                             advection_data,
                                                             nonlinear_data,
                                                             phi,
                                                             value_result,
                                                             gradient_result);

              phi.submit_value(value_result, q);
              phi.submit_gradient(gradient_result, q);
            }
        }
      else
        {
          AssertThrow(false, ExcNotImplemented());
          (void)phi;
        }
    }

    const std::vector<std::shared_ptr<TrilinosWrappers::SparseMatrix>> &
    get_block_system_matrix() const
    {
      const bool system_matrix_is_empty = this->block_system_matrix.size() == 0;

      if (system_matrix_is_empty)
        {
          MyScope scope(this->timer,
                        this->label + "::block_matrix::sp",
                        this->do_timing);

          AssertDimension(this->matrix_free.get_dof_handler(this->dof_index)
                            .get_fe()
                            .n_components(),
                          1);

          const auto &dof_handler =
            this->matrix_free.get_dof_handler(this->dof_index);

          TrilinosWrappers::SparsityPattern dsp;
          dsp.reinit(dof_handler.locally_owned_dofs(),
                     dof_handler.locally_owned_dofs(),
                     DoFTools::extract_locally_relevant_dofs(dof_handler),
                     dof_handler.get_mpi_communicator(),
                     0);

          DoFTools::make_sparsity_pattern(dof_handler,
                                          dsp,
                                          this->constraints,
                                          this->matrix_free.get_quadrature());
          dsp.compress();

          this->block_system_matrix.resize(this->n_unique_components());
          for (unsigned int b = 0; b < this->n_unique_components(); ++b)
            {
              this->block_system_matrix[b] =
                std::make_shared<TrilinosWrappers::SparseMatrix>();
              this->block_system_matrix[b]->reinit(dsp);
            }

          this->pcout << std::endl;
          this->pcout << "Create block sparsity pattern (" << this->label
                      << ") with:" << std::endl;
          this->pcout << " - number of blocks: " << this->n_unique_components()
                      << std::endl;
          this->pcout << " - NNZ:              "
                      << this->block_system_matrix[0]->n_nonzero_elements()
                      << std::endl;
          this->pcout << std::endl;
        }

      {
        MyScope scope(this->timer,
                      this->label + "::block_matrix::compute",
                      this->do_timing);

        if (system_matrix_is_empty == false)
          for (unsigned int b = 0; b < this->n_unique_components(); ++b)
            *this->block_system_matrix[b] = 0.0; // clear existing content

        const unsigned int dof_no                   = 0;
        const unsigned int quad_no                  = 0;
        const unsigned int first_selected_component = 0;

        FECellIntegrator<dim, 1, Number, VectorizedArrayType> integrator(
          this->matrix_free, dof_no, quad_no);

        const unsigned int dofs_per_cell = integrator.dofs_per_cell;

        using MatrixType = TrilinosWrappers::SparseMatrix;

        std::vector<types::global_dof_index> dof_indices(dofs_per_cell);
        std::array<std::vector<types::global_dof_index>,
                   VectorizedArrayType::size()>
          dof_indices_mf;
        dof_indices_mf.fill(
          std::vector<types::global_dof_index>(dofs_per_cell));

        std::array<FullMatrix<typename MatrixType::value_type>,
                   VectorizedArrayType::size()>
          matrices;

        std::fill_n(matrices.begin(),
                    VectorizedArrayType::size(),
                    FullMatrix<typename MatrixType::value_type>(dofs_per_cell,
                                                                dofs_per_cell));

        const auto lexicographic_numbering =
          this->matrix_free
            .get_shape_info(dof_no,
                            quad_no,
                            first_selected_component,
                            integrator.get_active_fe_index(),
                            integrator.get_active_quadrature_index())
            .lexicographic_numbering;

        const auto &free_energy = nonlinear_operator.get_free_energy();
        const auto &L           = data.get_mobility().Lgb();
        const auto &kappa_p     = data.kappa_p;
        const auto  weight      = data.time_data.get_primary_weight();

        const auto &component_table = this->data.get_component_table();

        std::vector<VectorizedArrayType> etas(this->n_grains());

        AdvectionVelocityData<dim, Number, VectorizedArrayType> advection_data(
          this->advection, this->data);

        for (unsigned int cell = 0; cell < this->matrix_free.n_cell_batches();
             ++cell)
          {
            integrator.reinit(cell);

            const SinteringNonLinearData<dim, VectorizedArrayType>
              nonlinear_data{data.get_nonlinear_values()[cell],
                             data.get_nonlinear_gradients()[cell]};

            const unsigned int n_filled_lanes =
              this->matrix_free.n_active_entries_per_cell_batch(cell);

            advection_data.reinit(cell);

            // 1) get indices
            for (unsigned int v = 0; v < n_filled_lanes; ++v)
              {
                const auto cell_v =
                  this->matrix_free.get_cell_iterator(cell, v, dof_no);

                if (this->matrix_free.get_mg_level() !=
                    numbers::invalid_unsigned_int)
                  cell_v->get_mg_dof_indices(dof_indices);
                else
                  cell_v->get_dof_indices(dof_indices);

                for (unsigned int j = 0; j < dof_indices.size(); ++j)
                  dof_indices_mf[v][j] =
                    dof_indices[lexicographic_numbering[j]];
              }

            AlignedVector<VectorizedArrayType> scaling(integrator.n_q_points);

            for (unsigned int q = 0; q < integrator.n_q_points; ++q)
              {
                const auto &val = nonlinear_data.values[q];

                switch (free_energy_approximation)
                  {
                    case 0:
                      // nothing to do -> done later
                      break;
                    case 1:
                      // nothing to do
                      break;
                    case 2:
                      {
                        const auto free_energy_eval =
                          free_energy.template eval<EnergySecond>(
                            val, this->n_components());
                        for (unsigned int b = 0; b < this->n_components(); ++b)
                          scaling[q] = scaling[q] +
                                       free_energy_eval.d2f_detai2(val[2 + b]);
                        scaling[q] = scaling[q] /
                                     static_cast<Number>(this->n_components());
                      }
                      break;
                    case 3:
                      {
                        const auto free_energy_eval =
                          free_energy.template eval<EnergySecond>(
                            val, this->n_components());
                        for (unsigned int b = 0; b < this->n_components(); ++b)
                          for (unsigned int v = 0;
                               v < VectorizedArrayType::size();
                               ++v)
                            {
                              const auto temp =
                                free_energy_eval.d2f_detai2(val[2 + b])[v];
                              scaling[q][v] =
                                std::abs(scaling[q][v]) > std::abs(temp) ?
                                  scaling[q][v] :
                                  temp;
                            }
                      }
                      break;
                    default:
                      AssertThrow(false, ExcNotImplemented());
                  }
              }

            // 2) loop over all blocks
            for (unsigned int b = 0; b < this->n_unique_components(); ++b)
              {
                if (free_energy_approximation == 0)
                  {
                    for (unsigned int q = 0; q < integrator.n_q_points; ++q)
                      {
                        const auto &val = nonlinear_data.values[q];
                        const auto  free_energy_eval =
                          free_energy.template eval<EnergySecond>(
                            val, this->n_components());

                        scaling[q] = free_energy_eval.d2f_detai2(val[2 + b]);
                      }
                  }

                // 2a) compute columns of blocks
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  {
                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      integrator.begin_dof_values()[i] =
                        static_cast<Number>(i == j);

                    integrator.evaluate(EvaluationFlags::values |
                                        EvaluationFlags::gradients);

                    for (unsigned int q = 0; q < integrator.n_q_points; ++q)
                      {
                        auto value    = integrator.get_value(q);
                        auto gradient = integrator.get_gradient(q);

                        if (free_energy_approximation == 0 &&
                            component_table.size(0) > 0)
                          if (component_table[cell][b] == false)
                            {
                              value    = VectorizedArrayType();
                              gradient = Tensor<1, dim, VectorizedArrayType>();
                            }

                        auto value_result =
                          value * weight + L * scaling[q] * value;
                        auto gradient_result = L * kappa_p * gradient;

                        if (free_energy_approximation == 0 &&
                            this->advection.enabled())
                          nonlinear_operator.precondition_advection_ac(
                            cell,
                            q,
                            b,
                            advection_data,
                            nonlinear_data,
                            integrator,
                            value_result,
                            gradient_result);


                        if (free_energy_approximation == 0 &&
                            component_table.size(0) > 0)
                          if (component_table[cell][b] == false)
                            {
                              value_result = VectorizedArrayType();
                              gradient_result =
                                Tensor<1, dim, VectorizedArrayType>();
                            }

                        integrator.submit_value(value_result, q);
                        integrator.submit_gradient(gradient_result, q);
                      }

                    integrator.integrate(
                      EvaluationFlags::EvaluationFlags::values |
                      EvaluationFlags::EvaluationFlags::gradients);

                    for (unsigned int i = 0; i < dofs_per_cell; ++i)
                      for (unsigned int v = 0; v < n_filled_lanes; ++v)
                        matrices[v](i, j) = integrator.begin_dof_values()[i][v];
                  }

                // 2b) compute columns of blocks
                for (unsigned int v = 0; v < n_filled_lanes; ++v)
                  {
                    // new: remove small entries (TODO: only for FE_Q_iso_1)
                    Number max = 0.0;

                    for (unsigned int i = 0; i < matrices[v].m(); ++i)
                      for (unsigned int j = 0; j < matrices[v].n(); ++j)
                        max = std::max(max, std::abs(matrices[v][i][j]));

                    for (unsigned int i = 0; i < matrices[v].m(); ++i)
                      for (unsigned int j = 0; j < matrices[v].n(); ++j)
                        if (std::abs(matrices[v][i][j]) < 1e-10 * max)
                          matrices[v][i][j] = 0.0;

                    this->constraints.distribute_local_to_global(
                      matrices[v],
                      dof_indices_mf[v],
                      *this->block_system_matrix[b]);
                  }
              }
          }
      }

      for (unsigned int b = 0; b < this->n_unique_components(); ++b)
        {
          auto &matrix = *this->block_system_matrix[b];

          matrix.compress(VectorOperation::add);

          const auto &component_table = this->data.get_component_table();

          if (free_energy_approximation == 0 && component_table.size(0) > 0)
            {
              const auto range = matrix.local_range();

              for (unsigned int r = range.first; r < range.second; ++r)
                {
                  auto entry = matrix.begin(r);
                  auto end   = matrix.end(r);

                  for (; entry != end; ++entry)
                    if (entry->row() == entry->column() &&
                        entry->value() == 0.0)
                      entry->value() = 1.0;
                }

              matrix.compress(VectorOperation::insert);
            }
        }

      return this->block_system_matrix;
    }

  private:
    const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                          &nonlinear_operator;
    const SinteringOperatorData<dim, VectorizedArrayType> &data;
    const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection;

    const unsigned int free_energy_approximation;
    const bool         single_block;
  };


  template <int dim, typename Number, typename VectorizedArrayType>
  class MassMatrix
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          MassMatrix<dim, Number, VectorizedArrayType>>
  {
  public:
    MassMatrix(const MatrixFree<dim, Number, VectorizedArrayType> &matrix_free,
               const AffineConstraints<Number>                    &constraints)
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     MassMatrix<dim, Number, VectorizedArrayType>>(
          matrix_free,
          constraints,
          0,
          "mass_matrix_op")
    {}

    unsigned int
    n_components() const override
    {
      return 1;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_grains == -1);

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          phi.submit_value(phi.get_value(q), q);
          phi.submit_gradient(typename FECellIntegratorType::gradient_type(),
                              q);
        }
    }
  };

  template <typename T>
  std::unique_ptr<Preconditioners::PreconditionerBase<typename T::value_type>>
  create_preconditioner(const T &op, const PreconditionerData &config)
  {
    const auto &type = config.type;

    if (type == "AMG" || type == "BlockAMG")
      {
        TrilinosWrappers::PreconditionAMG::AdditionalData ad;
        ad.smoother_sweeps = config.amg_data.smoother_sweeps;
        ad.n_cycles        = config.amg_data.n_cycles;
        return Preconditioners::create(op, type, ad);
      }
    else if (type == "ILU" || type == "BlockILU")
      {
        TrilinosWrappers::PreconditionILU::AdditionalData ad;
        ad.ilu_fill = config.ilu_data.ilu_fill;
        ad.ilu_atol = config.ilu_data.ilu_atol;
        ad.ilu_rtol = config.ilu_data.ilu_rtol;
        ad.overlap  = config.ilu_data.overlap;
        return Preconditioners::create(op, type, ad);
      }
    else if (type == "IC")
      {
        TrilinosWrappers::PreconditionIC::AdditionalData ad;
        ad.ic_fill = config.ic_data.ic_fill;
        ad.ic_atol = config.ic_data.ic_atol;
        ad.ic_rtol = config.ic_data.ic_rtol;
        ad.overlap = config.ic_data.overlap;
        return Preconditioners::create(op, type, ad);
      }
    else
      {
        return Preconditioners::create(op, type);
      }
  }

  // A sub-problem of the system together with its preconditioner
  template <typename Number>
  class PreconditionerBlock
  {
  public:
    using BlockVectorType =
      typename Preconditioners::PreconditionerBase<Number>::BlockVectorType;

    virtual ~PreconditionerBlock() = default;

    // Number of vector blocks covered by the sub-problem
    virtual unsigned int
    n_blocks() const = 0;

    virtual void
    update() = 0;

    virtual void
    vmult(BlockVectorType &dst, const BlockVectorType &src) const = 0;

    virtual void
    clear() = 0;

    virtual std::size_t
    memory_consumption() const = 0;
  };

  template <typename Operator>
  class OperatorPreconditionerBlock
    : public PreconditionerBlock<typename Operator::value_type>
  {
  public:
    using Number = typename Operator::value_type;
    using BlockVectorType =
      typename PreconditionerBlock<Number>::BlockVectorType;

    OperatorPreconditionerBlock(
      std::unique_ptr<Operator>                                    op,
      std::unique_ptr<Preconditioners::PreconditionerBase<Number>> precon,
      const bool assemble_system_matrix,
      const bool print_stats)
      : op(std::move(op))
      , preconditioner(std::move(precon))
      , assemble_system_matrix(assemble_system_matrix)
      , print_stats(print_stats)
    {}

    unsigned int
    n_blocks() const override
    {
      return op->n_components();
    }

    void
    update() override
    {
      if (assemble_system_matrix)
        op->initialize_system_matrix(true, print_stats);

      preconditioner->do_update();
    }

    void
    vmult(BlockVectorType &dst, const BlockVectorType &src) const override
    {
      preconditioner->vmult(dst, src);
    }

    void
    clear() override
    {
      op->clear();
      preconditioner->clear();
    }

    std::size_t
    memory_consumption() const override
    {
      return MyMemoryConsumption::memory_consumption(op) +
             MyMemoryConsumption::memory_consumption(preconditioner);
    }

  private:
    // The preconditioner refers to the operator, so it has to be declared last
    std::unique_ptr<Operator>                                    op;
    std::unique_ptr<Preconditioners::PreconditionerBase<Number>> preconditioner;

    // Blocked variants assemble their own matrices on demand
    const bool assemble_system_matrix;
    const bool print_stats;
  };

  template <typename Operator>
  class MGOperatorPreconditionerBlock
    : public PreconditionerBlock<typename Operator::value_type>
  {
  public:
    using Number = typename Operator::value_type;
    using BlockVectorType =
      typename PreconditionerBlock<Number>::BlockVectorType;

    template <typename Transfer>
    MGOperatorPreconditionerBlock(
      MGLevelObject<std::shared_ptr<Operator>> operators_in,
      const Transfer                          &transfer,
      const std::string                       &label)
      : operators(std::move(operators_in))
      , preconditioner(Preconditioners::create(operators, transfer, label))
    {}

    unsigned int
    n_blocks() const override
    {
      return operators[operators.max_level()]->n_components();
    }

    void
    update() override
    {
      preconditioner->do_update();
    }

    void
    vmult(BlockVectorType &dst, const BlockVectorType &src) const override
    {
      preconditioner->vmult(dst, src);
    }

    void
    clear() override
    {
      for (unsigned int l = operators.min_level(); l <= operators.max_level();
           ++l)
        if (operators[l])
          operators[l]->clear();

      preconditioner->clear();
    }

    std::size_t
    memory_consumption() const override
    {
      return MyMemoryConsumption::memory_consumption(operators) +
             MyMemoryConsumption::memory_consumption(preconditioner);
    }

  private:
    // The preconditioner refers to the operators, so it has to be declared last
    MGLevelObject<std::shared_ptr<Operator>>                     operators;
    std::unique_ptr<Preconditioners::PreconditionerBase<Number>> preconditioner;
  };

  template <typename Operator>
  std::unique_ptr<PreconditionerBlock<typename Operator::value_type>>
  create_preconditioner_block(std::unique_ptr<Operator> op,
                              const PreconditionerData &config,
                              const bool                assemble_system_matrix,
                              const bool                print_stats)
  {
    auto preconditioner = create_preconditioner(*op, config);

    return std::make_unique<OperatorPreconditionerBlock<Operator>>(
      std::move(op),
      std::move(preconditioner),
      assemble_system_matrix,
      print_stats);
  }

  // Rule that combines the preconditioners of the sub-problems into a single
  // preconditioner of the whole system
  template <typename Number>
  class BlockCombination
  {
  public:
    using BlockVectorType =
      typename PreconditionerBlock<Number>::BlockVectorType;
    using Blocks = std::vector<std::unique_ptr<PreconditionerBlock<Number>>>;

    virtual ~BlockCombination() = default;

    // offsets[i] is the first vector block of blocks[i]
    virtual void
    vmult(BlockVectorType                 &dst,
          const BlockVectorType           &src,
          const Blocks                    &blocks,
          const std::vector<unsigned int> &offsets,
          MyTimerOutput                   &timer) const = 0;
  };

  // Block Jacobi: the sub-problems are treated independently
  template <typename Number>
  class DiagonalBlockCombination : public BlockCombination<Number>
  {
  public:
    using BlockVectorType = typename BlockCombination<Number>::BlockVectorType;
    using Blocks          = typename BlockCombination<Number>::Blocks;

    void
    vmult(BlockVectorType                 &dst,
          const BlockVectorType           &src,
          const Blocks                    &blocks,
          const std::vector<unsigned int> &offsets,
          MyTimerOutput                   &timer) const override
    {
      for (unsigned int i = 0; i < blocks.size(); ++i)
        {
          MyScope scope(timer, "precon::vmult::precon_" + std::to_string(i));

          const auto dst_view = dst.create_view(offsets[i], offsets[i + 1]);
          const auto src_view = src.create_view(offsets[i], offsets[i + 1]);

          blocks[i]->vmult(*dst_view, *src_view);
        }
    }
  };

  // Block Gauss-Seidel: the sub-problems are visited in the given order and
  // the coupling between them is taken from the full operator
  template <typename Number>
  class GaussSeidelBlockCombination : public BlockCombination<Number>
  {
  public:
    using BlockVectorType = typename BlockCombination<Number>::BlockVectorType;
    using Blocks          = typename BlockCombination<Number>::Blocks;

    using OperatorApplication =
      std::function<void(BlockVectorType &, const BlockVectorType &)>;

    // With symmetric = true a backward sweep follows the forward one
    GaussSeidelBlockCombination(OperatorApplication       apply_operator,
                                std::vector<unsigned int> order,
                                const bool                symmetric)
      : apply_operator(std::move(apply_operator))
      , order(std::move(order))
      , symmetric(symmetric)
    {}

    void
    vmult(BlockVectorType                 &dst,
          const BlockVectorType           &src,
          const Blocks                    &blocks,
          const std::vector<unsigned int> &offsets,
          MyTimerOutput                   &timer) const override
    {
      prepare_work_vector(work_rhs, src);

      dst = 0.;
      apply_stages(order, false, true, dst, src, blocks, offsets, timer);

      if (symmetric)
        {
          prepare_work_vector(work_z, src);

          // the last stage is not repeated
          const std::vector<unsigned int> backward(order.rbegin() + 1,
                                                   order.rend());
          apply_stages(backward, true, false, dst, src, blocks, offsets, timer);
        }
    }

  private:
    static void
    prepare_work_vector(BlockVectorType &work, const BlockVectorType &src)
    {
      if (work.n_blocks() != src.n_blocks() ||
          !work.partitioners_are_compatible(src))
        work.reinit(src);
    }

    // Stages in residual-correction form; with accumulate the corrections are
    // added to dst, otherwise they are written to it
    void
    apply_stages(const std::vector<unsigned int> &stages,
                 const bool                       accumulate,
                 const bool                       dst_is_zero,
                 BlockVectorType                 &dst,
                 const BlockVectorType           &src,
                 const Blocks                    &blocks,
                 const std::vector<unsigned int> &offsets,
                 MyTimerOutput                   &timer) const
    {
      for (unsigned int i = 0; i < stages.size(); ++i)
        {
          const unsigned int index = stages[i];
          const unsigned int start = offsets[index];
          const unsigned int end   = offsets[index + 1];

          const BlockVectorType *rhs = &src;

          if (!(i == 0 && dst_is_zero))
            {
              MyScope scope(timer, "precon::vmult::offdiagonal");

              apply_operator(work_rhs, dst);

              for (unsigned int b = start; b < end; ++b)
                work_rhs.block(b).sadd(-1., 1., src.block(b));

              rhs = &work_rhs;
            }

          MyScope scope(timer,
                        "precon::vmult::precon_" + std::to_string(index));

          const auto rhs_view = rhs->create_view(start, end);

          if (accumulate)
            {
              const auto z_view = work_z.create_view(start, end);

              blocks[index]->vmult(*z_view, *rhs_view);

              for (unsigned int b = start; b < end; ++b)
                dst.block(b).add(1., work_z.block(b));
            }
          else
            {
              const auto dst_view = dst.create_view(start, end);

              blocks[index]->vmult(*dst_view, *rhs_view);
            }
        }
    }

    const OperatorApplication       apply_operator;
    const std::vector<unsigned int> order;
    const bool                      symmetric;

    mutable BlockVectorType work_rhs, work_z;
  };

  template <int dim,
            typename Number,
            typename VectorizedArrayType,
            template <int dim_, typename Number_, typename VectorizedArrayType_>
            typename NonLinearOperator>
  class BlockPreconditioner2
    : public Preconditioners::PreconditionerBase<Number>
  {
  public:
    using VectorType =
      typename Preconditioners::PreconditionerBase<Number>::VectorType;
    using BlockVectorType =
      typename Preconditioners::PreconditionerBase<Number>::BlockVectorType;

    using value_type  = Number;
    using vector_type = VectorType;

    BlockPreconditioner2(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const SinteringOperatorData<dim, VectorizedArrayType> &sintering_data,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const BlockPreconditioner2Data                        &data,
      const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection,
      const bool print_stats = true)
      : data(data)
      , print_stats(print_stats)
    {
      AssertThrow((data.block_1.type != "GMG") &&
                    (data.block_1.type != "BlockGMG"),
                  ExcMessage("Use the other constructor!"));

      // Cahn-Hilliard
      add_block(create_preconditioner_block(
        std::make_unique<OperatorCahnHilliard<dim,
                                              Number,
                                              VectorizedArrayType,
                                              NonLinearOperator>>(
          nonlinear_operator,
          matrix_free,
          constraints,
          sintering_data,
          advection),
        data.block_0,
        true,
        print_stats));

      // Allen-Cahn
      const auto &type = data.block_1.type;

      if (type == "AMG" || type == "ILU" || type == "IC" ||
          type == "InverseDiagonalMatrix")
        add_block(create_preconditioner_block(
          std::make_unique<OperatorAllenCahn<dim,
                                             Number,
                                             VectorizedArrayType,
                                             NonLinearOperator>>(
            nonlinear_operator,
            matrix_free,
            constraints,
            sintering_data,
            advection),
          data.block_1,
          true,
          print_stats));
      else if (type == "BlockAMG" || type == "BlockILU")
        add_block(create_preconditioner_block(
          std::make_unique<OperatorAllenCahnBlocked<dim,
                                                    Number,
                                                    VectorizedArrayType,
                                                    NonLinearOperator>>(
            nonlinear_operator,
            matrix_free,
            constraints,
            sintering_data,
            advection,
            data.block_1_approximation),
          data.block_1,
          false,
          print_stats));
      else
        {
          AssertThrow(false, ExcNotImplemented());
        }

      set_combination(nonlinear_operator);
    }

    BlockPreconditioner2(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const SinteringOperatorData<dim, VectorizedArrayType> &sintering_data,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const BlockPreconditioner2Data                        &data,
      const AdvectionMechanism<dim, Number, VectorizedArrayType> &advection,
      const std::array<std::vector<unsigned int>, dim>
                                         &zero_constraints_indices,
      const double                        E  = 1.0,
      const double                        nu = 0.25,
      const Structural::MaterialPlaneType plane_type =
        Structural::MaterialPlaneType::none,
      const bool print_stats = true)
      : BlockPreconditioner2(nonlinear_operator,
                             sintering_data,
                             matrix_free,
                             constraints,
                             data,
                             advection,
                             print_stats)
    {
      // Solid
      add_block(create_preconditioner_block(
        std::make_unique<OperatorSolid<dim, Number, VectorizedArrayType>>(
          matrix_free,
          constraints,
          sintering_data,
          zero_constraints_indices,
          E,
          nu,
          plane_type),
        data.block_2,
        true,
        print_stats));

      set_combination(nonlinear_operator);
    }

    BlockPreconditioner2(
      const NonLinearOperator<dim, Number, VectorizedArrayType>
                                                            &nonlinear_operator,
      const SinteringOperatorData<dim, VectorizedArrayType> &sintering_data,
      const MatrixFree<dim, Number, VectorizedArrayType>    &matrix_free,
      const AffineConstraints<Number>                       &constraints,
      const MGLevelObject<SinteringOperatorData<dim, VectorizedArrayType>>
        &mg_sintering_data,
      const MGLevelObject<MatrixFree<dim, Number, VectorizedArrayType>>
                                                     &mg_matrix_free,
      const MGLevelObject<AffineConstraints<Number>> &mg_constraints,
      const std::shared_ptr<
        MGTransferMatrixFree<dim, typename VectorType::value_type>> &transfer,
      const BlockPreconditioner2Data                                &data,
      const bool print_stats = true)
      : data(data)
      , print_stats(print_stats)
    {
      AssertThrow(false, ExcNotImplemented());

      AdvectionMechanism<dim, Number, VectorizedArrayType> advection;

      const unsigned int min_level = mg_sintering_data.min_level();
      const unsigned int max_level = mg_sintering_data.max_level();

      AssertDimension(min_level, mg_matrix_free.min_level());
      AssertDimension(max_level, mg_matrix_free.max_level());
      AssertDimension(min_level, mg_constraints.min_level());
      AssertDimension(max_level, mg_constraints.max_level());

      // Cahn-Hilliard
      add_block(create_preconditioner_block(
        std::make_unique<OperatorCahnHilliard<dim,
                                              Number,
                                              VectorizedArrayType,
                                              NonLinearOperator>>(
          nonlinear_operator,
          matrix_free,
          constraints,
          sintering_data,
          advection),
        data.block_0,
        true,
        print_stats));

      // Allen-Cahn
      if (data.block_1.type == "GMG")
        {
          using Operator = OperatorAllenCahn<dim,
                                             Number,
                                             VectorizedArrayType,
                                             NonLinearOperator>;

          MGLevelObject<std::shared_ptr<Operator>> mg_operators(min_level,
                                                                max_level);
          for (unsigned int l = min_level; l <= max_level; ++l)
            {
              mg_operators[l] = std::make_shared<Operator>(nonlinear_operator,
                                                           mg_matrix_free[l],
                                                           mg_constraints[l],
                                                           mg_sintering_data[l],
                                                           advection);
              mg_operators[l]->set_timing(false);
            }

          add_block(std::make_unique<MGOperatorPreconditionerBlock<Operator>>(
            std::move(mg_operators), transfer, data.block_1.type));
        }
      else
        {
          using Operator = OperatorAllenCahnBlocked<dim,
                                                    Number,
                                                    VectorizedArrayType,
                                                    NonLinearOperator>;

          MGLevelObject<std::shared_ptr<Operator>> mg_operators(min_level,
                                                                max_level);
          for (unsigned int l = min_level; l <= max_level; ++l)
            {
              mg_operators[l] =
                std::make_shared<Operator>(nonlinear_operator,
                                           mg_matrix_free[l],
                                           mg_constraints[l],
                                           mg_sintering_data[l],
                                           advection,
                                           data.block_1_approximation);
              mg_operators[l]->set_timing(false);
            }

          add_block(std::make_unique<MGOperatorPreconditionerBlock<Operator>>(
            std::move(mg_operators), transfer, data.block_1.type));
        }

      set_combination(nonlinear_operator);
    }

    virtual void
    clear() override
    {
      for (auto &block : blocks)
        block->clear();
    }

    void
    vmult(VectorType &, const VectorType &) const override
    {
      Assert(false, ExcNotImplemented());
    }

    void
    vmult(BlockVectorType &dst, const BlockVectorType &src) const override
    {
      MyScope scope(timer, "precon::vmult");

      AssertDimension(offsets.back(), dst.n_blocks());
      AssertDimension(offsets.back(), src.n_blocks());

      combination->vmult(dst, src, blocks, offsets, timer);
    }

    void
    do_update() override
    {
      MyScope scope(timer, "precon::update");

      for (unsigned int i = 0; i < blocks.size(); ++i)
        {
          MyScope scope(timer, "precon::update::precon_" + std::to_string(i));

          blocks[i]->update();
        }
    }

    Preconditioners::UnderlyingEntity
    underlying_entity() const override
    {
      // This preconditioner is not dependent on the system of the original
      // nonlinear operator, but rather on its suboperators.
      return Preconditioners::UnderlyingEntity::None;
    }

    virtual std::size_t
    memory_consumption() const override
    {
      std::size_t result = 0;

      for (const auto &block : blocks)
        result += block->memory_consumption();

      return result;
    }

  private:
    void
    add_block(std::unique_ptr<PreconditionerBlock<Number>> block)
    {
      offsets.push_back(offsets.back() + block->n_blocks());
      blocks.push_back(std::move(block));
    }

    // To be called once all blocks are added: Cahn-Hilliard, Allen-Cahn and
    // optionally solid, in this order
    void
    set_combination(
      const NonLinearOperator<dim, Number, VectorizedArrayType> &nonlinear_op)
    {
      const auto &structure = data.structure;

      if (structure == "diagonal")
        {
          combination = std::make_unique<DiagonalBlockCombination<Number>>();
          return;
        }

      AssertThrow(structure == "lower" || structure == "upper" ||
                    structure == "symmetric_gs",
                  ExcNotImplemented());

      // sweep order: solid -> CH -> AC
      std::vector<unsigned int> order;
      if (blocks.size() > 2)
        order.push_back(2);
      order.push_back(0);
      order.push_back(1);

      if (structure == "upper")
        std::reverse(order.begin(), order.end());

      combination = std::make_unique<GaussSeidelBlockCombination<Number>>(
        [op = &nonlinear_op](BlockVectorType &dst, const BlockVectorType &src) {
          op->vmult(dst, src);
        },
        std::move(order),
        structure == "symmetric_gs");
    }

    // Sub-problems in the order of the vector blocks they cover
    std::vector<std::unique_ptr<PreconditionerBlock<Number>>> blocks;

    // First vector block of every sub-problem and the total number at the end
    std::vector<unsigned int> offsets{0};

    std::unique_ptr<BlockCombination<Number>> combination =
      std::make_unique<DiagonalBlockCombination<Number>>();

    // utility
    mutable MyTimerOutput timer;

    const BlockPreconditioner2Data data;

    const bool print_stats;
  };



  template <int dim, typename Number, typename VectorizedArrayType>
  class HelmholtzOperator
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          HelmholtzOperator<dim, Number, VectorizedArrayType>>
  {
  public:
    HelmholtzOperator(
      const MatrixFree<dim, Number, VectorizedArrayType> &matrix_free,
      const AffineConstraints<Number>                    &constraints,
      const unsigned int                                  n_components_)
      : OperatorBase<dim,
                     Number,
                     VectorizedArrayType,
                     HelmholtzOperator<dim, Number, VectorizedArrayType>>(
          matrix_free,
          constraints,
          0,
          "helmholtz_op")
      , n_components_(n_components_)
    {}

    unsigned int
    n_components() const override
    {
      return n_components_;
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      static_assert(n_grains == -1);

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          phi.submit_value(phi.get_value(q), q);
          phi.submit_gradient(phi.get_gradient(q), q);
        }
    }

  private:
    const unsigned int n_components_;
  };

} // namespace Sintering
