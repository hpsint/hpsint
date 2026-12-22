// ---------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the hpsint authors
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

#include <deal.II/base/table_handler.h>

#include <deal.II/matrix_free/tensor_product_kernels.h>

#include <pf-applications/base/mask.h>

#include <pf-applications/lac/dynamic_block_vector.h>

#include <pf-applications/numerics/power_helper.h>

#include <pf-applications/sintering/advection.h>
#include <pf-applications/sintering/operator_base.h>
#include <pf-applications/sintering/operator_sintering_data.h>

#include <pf-applications/grain_tracker/tracker.h>
#include <pf-applications/time_integration/solution_history.h>
#include <pf-applications/time_integration/time_integrators.h>

namespace Sintering
{
  using namespace dealii;

  template <typename VectorizedArrayType>
  class GrainGrowthFreeEnergy
  {
  private:
    double A;
    double B;

    // This class knows about the structure of the state vector
    template <bool with_power_4>
    class Evaluation
    {
    public:
      template <int n_grains>
      Evaluation(const double               A,
                 const double               B,
                 const VectorizedArrayType *state,
                 std::integral_constant<int, n_grains>)
        : A(A)
        , B(B)
      {
        etaPower2Sum = PowerHelper<n_grains, 2>::power_sum(state);

        if constexpr (with_power_4)
          {
            etaPower4Sum = PowerHelper<n_grains, 4>::power_sum(state);
            mixed_sum    = 0;
            for (unsigned int i = 0; i < n_grains; ++i)
              for (unsigned int j = i + 1; j < n_grains; ++j)
                mixed_sum += state[i] * state[i] * state[j] * state[j];
          }
      }

      template <typename VectorType, int n_grains>
      Evaluation(const double      A,
                 const double      B,
                 const VectorType &state,
                 std::integral_constant<int, n_grains>)
        : A(A)
        , B(B)
      {
        std::array<VectorizedArrayType, n_grains> etas;
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          etas[ig] = state[ig];

        etaPower2Sum = PowerHelper<n_grains, 2>::power_sum(etas);

        if constexpr (with_power_4)
          {
            etaPower4Sum = PowerHelper<n_grains, 4>::power_sum(etas);
            mixed_sum    = 0;
            for (unsigned int i = 0; i < n_grains; ++i)
              for (unsigned int j = i + 1; j < n_grains; ++j)
                mixed_sum += etas[i] * etas[i] * etas[j] * etas[j];
          }
      }

      template <typename VectorType>
      Evaluation(const double       A,
                 const double       B,
                 const VectorType  &state,
                 const unsigned int n_grains)
        : A(A)
        , B(B)
      {
        (void)n_grains;

        std::vector<VectorizedArrayType> etas(n_grains);
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          etas[ig] = state[ig];

        etaPower2Sum = PowerHelper<0, 2>::power_sum(etas);

        if constexpr (with_power_4)
          {
            etaPower4Sum = PowerHelper<0, 4>::power_sum(etas);
            mixed_sum    = 0;
            for (unsigned int i = 0; i < n_grains; ++i)
              for (unsigned int j = i + 1; j < n_grains; ++j)
                mixed_sum += etas[i] * etas[i] * etas[j] * etas[j];
          }
      }

      template <typename VectorType,
                int n_grains = SizeHelper<VectorType>::size>
      Evaluation(const double A, const double B, const VectorType &state)
        : A(A)
        , B(B)
      {
        etaPower2Sum = PowerHelper<n_grains, 2>::power_sum(state);

        if constexpr (with_power_4)
          {
            etaPower4Sum = PowerHelper<n_grains, 4>::power_sum(state);
            mixed_sum    = 0;
            for (unsigned int i = 0; i < n_grains; ++i)
              for (unsigned int j = i + 1; j < n_grains; ++j)
                mixed_sum += state[i] * state[i] * state[j] * state[j];
          }
      }

      DEAL_II_ALWAYS_INLINE VectorizedArrayType
      f() const
      {
        Assert(with_power_4,
               ExcMessage("The evaluator was initialized without "
                          " parameter with_power_4 enabled"));

        return -A / 2. * etaPower2Sum + B / 4. * etaPower4Sum + mixed_sum +
               1. / 4.;
      }

      DEAL_II_ALWAYS_INLINE VectorizedArrayType
      df_detai(const VectorizedArrayType &etai) const
      {
        const auto etai2 = etai * etai;
        const auto etai3 = etai * etai * etai;

        return -A * etai + B * etai3 + 2. * etai * (etaPower2Sum - etai2);
      }

      // TODO: remove this, has been kept to instantiate block preconditioners
      DEAL_II_ALWAYS_INLINE VectorizedArrayType
      d2f_dc2() const
      {
        return VectorizedArrayType(0.);
      }

      DEAL_II_ALWAYS_INLINE VectorizedArrayType
      d2f_detai2(const VectorizedArrayType &etai) const
      {
        const auto etai2 = etai * etai;

        return -A + 3. * B * etai2 + 2. * (etaPower2Sum - etai2);
      }

      DEAL_II_ALWAYS_INLINE VectorizedArrayType
      d2f_detaidetaj(const VectorizedArrayType &etai,
                     const VectorizedArrayType &etaj) const
      {
        return 4. * etai * etaj;
      }

    private:
      double              A;
      double              B;
      VectorizedArrayType mixed_sum;
      VectorizedArrayType etaPower2Sum;
      VectorizedArrayType etaPower4Sum;
    };

    template <typename Mask>
    using EvaluationConcrete =
      Evaluation<any_energy_eval_of_v<Mask, EnergyEvaluation::zero>>;

  public:
    static constexpr bool save_gradients = false;

    GrainGrowthFreeEnergy(double A, double B)
      : A(A)
      , B(B)
    {}

    template <typename Mask, int n_grains>
    EvaluationConcrete<Mask>
    eval(const VectorizedArrayType *state) const
    {
      return EvaluationConcrete<Mask>(A,
                                      B,
                                      state,
                                      std::integral_constant<int, n_grains>());
    }

    template <typename Mask>
    EvaluationConcrete<Mask>
    eval(const VectorizedArrayType *state, const unsigned int n_grains) const
    {
      return EvaluationConcrete<Mask>(A, B, state, n_grains);
    }

    template <typename Mask, typename VectorType>
    EvaluationConcrete<Mask>
    eval(const VectorType &state, const unsigned int n_grains) const
    {
      return EvaluationConcrete<Mask>(A, B, state, n_grains);
    }

    template <typename Mask, int n_grains, typename VectorType>
    EvaluationConcrete<Mask>
    eval(const VectorType &state) const
    {
      return EvaluationConcrete<Mask>(A,
                                      B,
                                      state,
                                      std::integral_constant<int, n_grains>());
    }

    template <typename Mask, typename VectorType>
    EvaluationConcrete<Mask>
    eval(const VectorType &state) const
    {
      return EvaluationConcrete<Mask>(A, B, state);
    }

    template <typename VectorType>
    DEAL_II_ALWAYS_INLINE void
    apply_d2f_detaidetaj(const VectorType          &L,
                         const VectorizedArrayType *etas,
                         const unsigned int         n_grains,
                         const VectorizedArrayType *value,
                         VectorizedArrayType       *value_result) const
    {
      if (n_grains <= 1)
        return; // nothing to do

      VectorizedArrayType temp;

      for (unsigned int ig = 1; ig < n_grains; ++ig)
        temp += etas[ig] * value[ig];

      for (unsigned int ig = 0; ig < n_grains; ++ig)
        value_result[ig] +=
          (L * 4.0) * etas[ig] * (temp - etas[ig] * value[ig]);
    }
  };

  template <int dim, typename Number, typename VectorizedArrayType>
  class GrainGrowthOperator
    : public OperatorBase<dim,
                          Number,
                          VectorizedArrayType,
                          GrainGrowthOperator<dim, Number, VectorizedArrayType>>
  {
  public:
    using T = GrainGrowthOperator<dim, Number, VectorizedArrayType>;

    using VectorType = LinearAlgebra::distributed::Vector<Number>;
    using BlockVectorType =
      LinearAlgebra::distributed::DynamicBlockVector<Number>;

    using value_type  = Number;
    using vector_type = VectorType;

    static constexpr unsigned int op_components_offset  = 0;
    static constexpr bool         concentration_as_void = false;

    GrainGrowthOperator(
      const MatrixFree<dim, Number, VectorizedArrayType>      &matrix_free,
      const AffineConstraints<Number>                         &constraints,
      const GrainGrowthFreeEnergy<VectorizedArrayType>        &free_energy,
      const SinteringOperatorData<dim, VectorizedArrayType>   &data,
      const TimeIntegration::SolutionHistory<BlockVectorType> &history,
      const bool                                               matrix_based)
      : OperatorBase<dim, Number, VectorizedArrayType, T>(matrix_free,
                                                          constraints,
                                                          0,
                                                          "sintering_op",
                                                          matrix_based)
      , free_energy(free_energy)
      , data(data)
      , history(history)
    {}

    ~GrainGrowthOperator()
    {}

    template <typename... Arg>
    static T
    create(
      const MatrixFree<dim, Number, VectorizedArrayType>      &matrix_free,
      const AffineConstraints<Number>                         &constraints,
      const GrainGrowthFreeEnergy<VectorizedArrayType>        &free_energy,
      const SinteringOperatorData<dim, VectorizedArrayType>   &sintering_data,
      const TimeIntegration::SolutionHistory<BlockVectorType> &solution_history,
      const AdvectionMechanism<dim, Number, VectorizedArrayType>
                &advection_mechanism,
      const bool matrix_based,
      Arg &&...)
    {
      (void)advection_mechanism;

      return T(matrix_free,
               constraints,
               free_energy,
               sintering_data,
               solution_history,
               matrix_based);
    }

    const SinteringOperatorData<dim, VectorizedArrayType> &
    get_data() const
    {
      return data;
    }

    template <int n_comp, int n_grains>
    void
    do_add_data_vectors_kernel(DataOut<dim>                &data_out,
                               const BlockVectorType       &vec,
                               const std::set<std::string> &fields_list) const
    {
      // Possible output options
      enum OutputFields
      {
        FieldBnds,
        FieldGb,
        FieldF,
        FieldDf,
        FieldD2f
      };

      constexpr unsigned int n_data_variants = 5;

      const std::array<std::tuple<std::string, OutputFields, unsigned int>,
                       n_data_variants>
        possible_entries = {{{"bnds", FieldBnds, 1},
                             {"gb", FieldGb, 1},
                             {"energy", FieldF, 1},
                             {"df", FieldD2f, n_grains},
                             {"d2f", FieldD2f, n_grains * (n_grains - 1) / 2}}};

      // Get active entries to output
      const auto [entries_mask, n_entries] =
        this->get_vector_output_entries_mask(possible_entries, fields_list);

      if (n_entries == 0)
        return;

      std::vector<VectorType> data_vectors(n_entries);

      for (auto &data_vector : data_vectors)
        this->matrix_free.initialize_dof_vector(data_vector, this->dof_index);

      FECellIntegrator<dim, n_comp, Number, VectorizedArrayType> fe_eval_all(
        this->matrix_free, this->dof_index);
      FECellIntegrator<dim, 1, Number, VectorizedArrayType> fe_eval(
        this->matrix_free, this->dof_index);

      MatrixFreeOperators::
        CellwiseInverseMassMatrix<dim, -1, 1, Number, VectorizedArrayType>
          inverse_mass_matrix(fe_eval);

      AlignedVector<VectorizedArrayType> buffer(fe_eval.n_q_points * n_entries);

      vec.update_ghost_values();

      std::vector<VectorizedArrayType> temp(n_entries);

      for (unsigned int cell = 0; cell < this->matrix_free.n_cell_batches();
           ++cell)
        {
          fe_eval_all.reinit(cell);
          fe_eval.reinit(cell);

          fe_eval_all.reinit(cell);
          fe_eval_all.read_dof_values_plain(vec);
          fe_eval_all.evaluate(EvaluationFlags::values |
                               EvaluationFlags::gradients);

          for (unsigned int q = 0; q < fe_eval.n_q_points; ++q)
            {
              const auto etas = fe_eval_all.get_value(q);

              unsigned int counter = 0;

              if (entries_mask[FieldBnds])
                temp[counter++] = PowerHelper<n_grains, 2>::power_sum(etas);

              if (entries_mask[FieldGb])
                {
                  VectorizedArrayType etaijSum = 0.0;
                  for (unsigned int i = 0; i < n_grains; ++i)
                    for (unsigned int j = 0; j < i; ++j)
                      etaijSum += etas[i] * etas[j];

                  temp[counter++] = etaijSum;
                }

              const auto free_energy_eval =
                free_energy.template eval<EnergyAll, n_grains>(etas);

              if (entries_mask[FieldF])
                temp[counter++] = free_energy_eval.f();

              if (entries_mask[FieldDf])
                for (unsigned int ig = 0; ig < n_grains; ++ig)
                  temp[counter++] = free_energy_eval.df_detai(etas[ig]);

              if (entries_mask[FieldD2f])
                for (unsigned int ig = 0; ig < n_grains; ++ig)
                  for (unsigned int jg = ig + 1; jg < n_grains; ++jg)
                    temp[counter++] =
                      free_energy_eval.d2f_detaidetaj(etas[ig], etas[jg]);

              for (unsigned int c = 0; c < n_entries; ++c)
                buffer[c * fe_eval.n_q_points + q] = temp[c];
            }

          for (unsigned int c = 0; c < n_entries; ++c)
            {
              inverse_mass_matrix.transform_from_q_points_to_basis(
                1,
                buffer.data() + c * fe_eval.n_q_points,
                fe_eval.begin_dof_values());

              fe_eval.set_dof_values_plain(data_vectors[c]);
            }
        }

      // TODO: remove once FEEvaluation::set_dof_values_plain()
      // sets the values of constrainging DoFs in the case of PBC
      for (unsigned int c = 0; c < n_entries; ++c)
        this->constraints.distribute(data_vectors[c]);

      vec.zero_out_ghost_values();

      // Write names of fields
      std::vector<std::string> names;
      if (entries_mask[FieldBnds])
        names.push_back("bnds");

      if (entries_mask[FieldGb])
        names.push_back("gb");

      if (entries_mask[FieldF])
        names.push_back("f");

      if (entries_mask[FieldD2f])
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          names.push_back("df_deta" + std::to_string(ig));

      if (entries_mask[FieldD2f])
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          {
            names.push_back("d2f_deta" + std::to_string(ig) + "2");

            for (unsigned int jg = ig + 1; jg < n_grains; ++jg)
              names.push_back("d2f_deta" + std::to_string(ig) + "deta" +
                              std::to_string(jg));
          }

      // Add data to output
      for (unsigned int c = 0; c < n_entries; ++c)
        {
          data_out.add_data_vector(data_vectors[c], names[c]);
        }
    }

    unsigned int
    n_components() const override
    {
      return this->data.n_components();
    }

    unsigned int
    n_grains() const
    {
      return this->data.n_components();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int n_grains)
    {
      return n_grains;
    }

    virtual EquationType
    equation_type(const unsigned int component) const override
    {
      (void)component;
      return EquationType::TimeDependent;
    }

    static constexpr unsigned int
    n_min_possible_components()
    {
      return 1;
    }

    template <int with_time_derivative>
    void
    evaluate_nonlinear_residual(
      BlockVectorType       &dst,
      const BlockVectorType &src,
      const std::function<void(const unsigned int, const unsigned int)>
        pre_operation = {},
      const std::function<void(const unsigned int, const unsigned int)>
        post_operation = {}) const
    {
      MyScope scope(this->timer,
                    "sintering_op::nonlinear_residual",
                    this->do_timing);

      std::function<void(const unsigned int, const unsigned int)>
        pre_operation_to_be_used = pre_operation;

      if (!pre_operation)
        // no pre-function is given -> attach function to clear dst vector
        pre_operation_to_be_used = [&](const auto start_range,
                                       const auto end_range) {
          for (unsigned int b = 0; b < internal::n_blocks(dst); ++b)

            std::memset(internal::block(dst, b).begin() + start_range,
                        0,
                        sizeof(Number) * (end_range - start_range));
        };

#define OPERATION(c, d)                                           \
  MyMatrixFreeTools::cell_loop_wrapper(                           \
    this->matrix_free,                                            \
    &GrainGrowthOperator::                                        \
      do_evaluate_nonlinear_residual<c, d, with_time_derivative>, \
    this,                                                         \
    dst,                                                          \
    src,                                                          \
    pre_operation_to_be_used,                                     \
    post_operation);
      EXPAND_OPERATIONS(OPERATION);
#undef OPERATION
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      AssertDimension(n_comp, n_grains);

      const unsigned int cell = phi.get_current_cell_index();

      const auto &nonlinear_values = this->data.get_nonlinear_values();

      const auto &free_energy = this->free_energy;
      const auto &mobility    = this->data.get_mobility();
      const auto &kappa_p     = this->data.kappa_p;
      const auto  weight      = this->data.time_data.get_primary_weight();
      const auto &L           = mobility.Lgb();

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          typename FECellIntegratorType::value_type    value_result;
          typename FECellIntegratorType::gradient_type gradient_result;

          const auto  value     = phi.get_value(q);
          const auto  gradient  = phi.get_gradient(q);
          const auto &lin_value = nonlinear_values[cell][q];

          const auto free_energy_eval =
            free_energy.template eval<EnergySecond, n_grains>(lin_value);

          // process eta rows
          for (unsigned int ig = 0; ig < n_grains; ++ig)
            {
              value_result[ig] +=
                value[ig] * weight +
                L * free_energy_eval.d2f_detai2(lin_value[ig]) * value[ig];

              gradient_result[ig] = L * kappa_p * gradient[ig];

              for (unsigned int jg = 0; jg < ig; ++jg)
                {
                  const auto d2f_detaidetaj =
                    free_energy_eval.d2f_detaidetaj(lin_value[ig],
                                                    lin_value[jg]);

                  value_result[ig] += L * d2f_detaidetaj * value[jg];
                  value_result[jg] += L * d2f_detaidetaj * value[ig];
                }
            }

          phi.submit_value(value_result, q);
          phi.submit_gradient(gradient_result, q);
        }
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ch(
      const unsigned int cell,
      const unsigned int q,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ac(
      const unsigned int cell,
      const unsigned int q,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ac(
      const unsigned int cell,
      const unsigned int q,
      const unsigned int igrain,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)igrain;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    /* Build scalar quantities to compute */
    auto
    build_domain_quantities_evaluators(
      const std::vector<std::string> &labels) const
    {
      using QuantityCallback = std::function<
        VectorizedArrayType(const VectorizedArrayType *,
                            const Tensor<1, dim, VectorizedArrayType> *)>;

      std::vector<std::string>      q_labels;
      std::vector<QuantityCallback> q_evaluators;

      for (const auto &qty : labels)
        {
          if (qty == "gb_area")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                VectorizedArrayType eta_ij_sum = 0.0;
                for (unsigned int i = 0; i < data.n_grains(); ++i)
                  for (unsigned int j = i + 1; j < data.n_grains(); ++j)
                    eta_ij_sum += value[i] * value[j];

                return eta_ij_sum;
              });
          else if (qty == "avg_grain_size")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                VectorizedArrayType eta_i2_sum = 0.0;
                for (unsigned int i = 0; i < data.n_grains(); ++i)
                  eta_i2_sum += value[i] * value[i];

                return eta_i2_sum;
              });
          else if (qty == "free_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                VectorizedArrayType energy(0.0);

                for (unsigned int ig = 0; ig < data.n_grains(); ++ig)
                  energy += gradient[ig].norm_square();

                energy *= 0.5 * data.kappa_p;

                const auto free_energy_eval =
                  free_energy.template eval<EnergyZero>(value, data.n_grains());

                energy += free_energy_eval.f();

                return energy;
              });
          else if (qty == "bulk_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                const auto free_energy_eval =
                  free_energy.template eval<EnergyZero>(value, data.n_grains());

                return free_energy_eval.f();
              });
          else if (qty == "interface_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)value;

                VectorizedArrayType energy(0.0);

                for (unsigned int ig = 0; ig < data.n_grains(); ++ig)
                  energy += gradient[ig].norm_square();
                energy *= 0.5 * data.kappa_p;

                return energy;
              });
          else if (qty == "order_params")
            for (unsigned int i = 0; i < MAX_SINTERING_GRAINS; ++i)
              {
                // The number of order parameters can vary so we will output the
                // maximum number of them. The unused order parameters will be
                // simply filled with zeros.
                q_labels.push_back("op_" + std::to_string(i));

                q_evaluators.emplace_back(
                  [this,
                   i](const VectorizedArrayType                 *value,
                      const Tensor<1, dim, VectorizedArrayType> *gradient) {
                    (void)gradient;

                    return i < data.n_grains() ? value[i] : 0.;
                  });
              }
          else if (qty == "control_vol")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)value;
                (void)gradient;

                return VectorizedArrayType(1.);
              });
          else
            AssertThrow(false,
                        ExcMessage("Invalid domain integral provided: " + qty));

          if (qty != "order_params")
            q_labels.push_back(qty);
        }

      AssertDimension(q_labels.size(), q_evaluators.size());

      return std::make_tuple(q_labels, q_evaluators);
    }

    const GrainGrowthFreeEnergy<VectorizedArrayType> &
    get_free_energy() const
    {
      return free_energy;
    }

  private:
    template <int n_comp, int n_grains, int with_time_derivative>
    void
    do_evaluate_nonlinear_residual(
      const MatrixFree<dim, Number, VectorizedArrayType> &matrix_free,
      BlockVectorType                                    &dst,
      const BlockVectorType                              &src,
      const std::pair<unsigned int, unsigned int>        &range) const
    {
      AssertDimension(n_comp, n_grains);

      FECellIntegrator<dim, n_comp, Number, VectorizedArrayType> phi(
        matrix_free, this->dof_index);

      TimeIntegration::TimeCellIntegrator time_phi(
        phi,
        this->data.time_data.get_weights().begin(),
        this->data.time_data.get_weights().end());

      const auto &mobility = this->data.get_mobility();
      const auto &kappa_p  = this->data.kappa_p;
      const auto &order    = this->data.time_data.get_order();
      const auto &L        = mobility.Lgb();

      const auto old_solutions = this->history.get_old_solutions();

      for (auto cell = range.first; cell < range.second; ++cell)
        {
          phi.reinit(cell);
          phi.gather_evaluate(src,
                              EvaluationFlags::EvaluationFlags::values |
                                EvaluationFlags::EvaluationFlags::gradients);

          if (with_time_derivative)
            for (unsigned int i = 0; i < order; ++i)
              {
                time_phi[i].reinit(cell);
                time_phi[i].read_dof_values_plain(*old_solutions[i]);
                time_phi[i].evaluate(EvaluationFlags::EvaluationFlags::values);
              }

          for (unsigned int q = 0; q < phi.n_q_points; ++q)
            {
              const auto etas      = phi.get_value(q);
              const auto etas_grad = phi.get_gradient(q);

              const auto free_energy_eval =
                free_energy.template eval<EnergyFirst, n_grains>(etas);

              typename FECellIntegrator<dim,
                                        n_comp,
                                        Number,
                                        VectorizedArrayType>::value_type
                value_result;
              typename FECellIntegrator<dim,
                                        n_comp,
                                        Number,
                                        VectorizedArrayType>::gradient_type
                gradient_result;

              // AC equations
              for (unsigned int ig = 0; ig < n_grains; ++ig)
                {
                  value_result[ig] = L * free_energy_eval.df_detai(etas[ig]);

                  if (with_time_derivative)
                    TimeIntegration::compute_time_derivative(
                      value_result[ig], etas, time_phi, ig, q);

                  gradient_result[ig] = L * kappa_p * etas_grad[ig];
                }

              phi.submit_value(value_result, q);
              phi.submit_gradient(gradient_result, q);
            }
          phi.integrate_scatter(EvaluationFlags::EvaluationFlags::values |
                                  EvaluationFlags::EvaluationFlags::gradients,
                                dst);
        }
    }

  protected:
    const GrainGrowthFreeEnergy<VectorizedArrayType>         free_energy;
    const SinteringOperatorData<dim, VectorizedArrayType>   &data;
    const TimeIntegration::SolutionHistory<BlockVectorType> &history;
  };

  /* Grain growth operator with a grain boundary mobility L depending on the
   * types (normal/abnormal) of the grains meeting at the boundary. L is
   * interpolated from the pair mobilities and treated as constant in the weak
   * form and in the tangent. Grain types are taken from the grain tracker via
   * update_grain_types(), which has to be called after each tracker run. */
  template <int dim, typename Number, typename VectorizedArrayType>
  class AnisotropicGrainGrowthOperator
    : public OperatorBase<
        dim,
        Number,
        VectorizedArrayType,
        AnisotropicGrainGrowthOperator<dim, Number, VectorizedArrayType>>
  {
  public:
    using T = AnisotropicGrainGrowthOperator<dim, Number, VectorizedArrayType>;

    using VectorType = LinearAlgebra::distributed::Vector<Number>;
    using BlockVectorType =
      LinearAlgebra::distributed::DynamicBlockVector<Number>;

    using value_type  = Number;
    using vector_type = VectorType;

    static constexpr unsigned int op_components_offset  = 0;
    static constexpr bool         concentration_as_void = false;
    static constexpr bool         use_grain_types       = true;

    AnisotropicGrainGrowthOperator(
      const MatrixFree<dim, Number, VectorizedArrayType>      &matrix_free,
      const AffineConstraints<Number>                         &constraints,
      const GrainGrowthFreeEnergy<VectorizedArrayType>        &free_energy,
      const SinteringOperatorData<dim, VectorizedArrayType>   &data,
      const TimeIntegration::SolutionHistory<BlockVectorType> &history,
      const bool                                               matrix_based)
      : OperatorBase<dim, Number, VectorizedArrayType, T>(matrix_free,
                                                          constraints,
                                                          0,
                                                          "sintering_op",
                                                          matrix_based)
      , free_energy(free_energy)
      , data(data)
      , history(history)
    {}

    ~AnisotropicGrainGrowthOperator()
    {}

    template <typename... Arg>
    static T
    create(
      const MatrixFree<dim, Number, VectorizedArrayType>      &matrix_free,
      const AffineConstraints<Number>                         &constraints,
      const GrainGrowthFreeEnergy<VectorizedArrayType>        &free_energy,
      const SinteringOperatorData<dim, VectorizedArrayType>   &sintering_data,
      const TimeIntegration::SolutionHistory<BlockVectorType> &solution_history,
      const AdvectionMechanism<dim, Number, VectorizedArrayType>
                &advection_mechanism,
      const bool matrix_based,
      Arg &&...)
    {
      (void)advection_mechanism;

      return T(matrix_free,
               constraints,
               free_energy,
               sintering_data,
               solution_history,
               matrix_based);
    }

    const SinteringOperatorData<dim, VectorizedArrayType> &
    get_data() const
    {
      return data;
    }

    /* Rebuild the [cell batch][order parameter] table of grain types. The
     * types themselves are constant, but the grain occupying a given order
     * parameter in a given cell changes with remapping, AMR and motion. */
    void
    update_grain_types(const GrainTracker::Tracker<dim, Number> &grain_tracker)
    {
      const unsigned int n_cells = this->matrix_free.n_cell_batches();

      grain_types.reinit(n_cells, this->n_grains());
      grain_types.fill(VectorizedArrayType(0.));

      grain_cos2phi.reinit(n_cells, this->n_grains());
      grain_cos2phi.fill(VectorizedArrayType(0.));
      grain_sin2phi.reinit(n_cells, this->n_grains());
      grain_sin2phi.fill(VectorizedArrayType(0.));

      // The preferred directions are determined only once, at the first call
      // (i.e. right after the abnormal grains have been selected), and then
      // kept constant. Every call only scatters the stored per-grain values
      // to the cells, because the order parameter carrying a grain changes.
      if (gb_angle_anisotropy_strength != 0. && !directions_initialized)
        compute_preferred_directions(grain_tracker);

      for (unsigned int cell = 0; cell < n_cells; ++cell)
        for (unsigned int v = 0;
             v < this->matrix_free.n_active_entries_per_cell_batch(cell);
             ++v)
          {
            const auto cell_index =
              this->matrix_free.get_cell_iterator(cell, v)
                ->global_active_cell_index();

            for (unsigned int ig = 0; ig < this->n_grains(); ++ig)
              {
                const auto particle_id =
                  grain_tracker.get_particle_index(ig, cell_index);
                if (particle_id == numbers::invalid_unsigned_int)
                  continue;

                const auto grain_id =
                  grain_tracker.get_grain_and_segment(ig, particle_id).first;
                if (grain_id == numbers::invalid_unsigned_int)
                  continue;

                if (grain_tracker.get_grains().at(grain_id).get_grain_type() ==
                    GrainTracker::Grain<dim>::Abnormal)
                  {
                    grain_types[cell][ig][v] = 1.;

                    const auto dir = preferred_directions.find(grain_id);
                    if (dir != preferred_directions.end())
                      {
                        grain_cos2phi[cell][ig][v] = dir->second.first;
                        grain_sin2phi[cell][ig][v] = dir->second.second;
                      }
                  }
              }
          }
    }

    /* Orientation dependent mobility L = L_0 (1 + d_L cos(2(theta-phi)))
     * of boundaries involving abnormal grains (L_na and L_aa pairs only),
     * strength = d_L (|d_L| < 1 keeps L positive). The preferred direction
     * phi is not a parameter: it is the initial major axis of each abnormal
     * grain, determined once in update_grain_types(). With d_L > 0 the
     * boundaries whose normals are aligned with phi (the grain tips) are
     * fastest, so each abnormal grain elongates along its initial axis. */
    void
    set_gb_angle_anisotropy(const double strength)
    {
      AssertThrow(std::abs(strength) < 1.,
                  ExcMessage("Mobility anisotropy strength must satisfy "
                             "|d_L| < 1 to keep the mobility positive."));

      gb_angle_anisotropy_strength = strength;
    }

    /* Preferred direction (major axis) of every abnormal grain, computed
     * ONCE from the grain shapes at the time of the call and then kept
     * constant for the rest of the simulation (stored per grain id, which the
     * grain tracker keeps stable through remapping).
     *
     * The axis is obtained from the second moments of the grain's cells,
     * independent of the grain representation used by the tracker, and only
     * for abnormal grains: one pass over the locally owned cells and a single
     * small MPI reduction. Moments are taken per segment relative to the
     * segment center, and the largest segment is used, so grains split by
     * periodic boundaries need no unwrapping. With the covariance C of the
     * segment (projected onto the x-y plane), the major axis angle phi obeys
     *   tan(2 phi) = 2 C_xy / (C_xx - C_yy),
     * so (cos 2phi, sin 2phi) follow without an eigensolver; the doubled angle
     * also removes the sign ambiguity of an axis. */
    void
    compute_preferred_directions(
      const GrainTracker::Tracker<dim, Number> &grain_tracker)
    {
      preferred_directions.clear();

      // Index all (grain, segment) pairs of abnormal grains. The grains map is
      // identical on all ranks, so the indexing is consistent for the
      // reduction below.
      std::map<std::pair<unsigned int, unsigned int>, unsigned int> slot;
      std::vector<Point<dim>> segment_centers;
      for (const auto &[grain_id, grain] : grain_tracker.get_grains())
        if (grain.get_grain_type() == GrainTracker::Grain<dim>::Abnormal)
          for (unsigned int sid = 0; sid < grain.get_segments().size(); ++sid)
            {
              slot.emplace(std::make_pair(grain_id, sid), slot.size());
              segment_centers.push_back(grain.get_segments()[sid].get_center());
            }

      // Per slot: measure, first moments (x, y), second moments (xx, yy, xy)
      constexpr unsigned int n_moments = 6;
      std::vector<double>    moments(slot.size() * n_moments, 0.);

      for (unsigned int cell = 0; cell < this->matrix_free.n_cell_batches();
           ++cell)
        for (unsigned int v = 0;
             v < this->matrix_free.n_active_entries_per_cell_batch(cell);
             ++v)
          {
            const auto cell_it = this->matrix_free.get_cell_iterator(cell, v);
            const auto cell_index = cell_it->global_active_cell_index();

            for (unsigned int ig = 0; ig < this->n_grains(); ++ig)
              {
                const auto particle_id =
                  grain_tracker.get_particle_index(ig, cell_index);
                if (particle_id == numbers::invalid_unsigned_int)
                  continue;

                const auto [grain_id, segment_id] =
                  grain_tracker.get_grain_and_segment(ig, particle_id);
                if (grain_id == numbers::invalid_unsigned_int)
                  continue;

                const auto it = slot.find(std::make_pair(grain_id, segment_id));
                if (it == slot.end())
                  continue; // not an abnormal grain

                const auto r = cell_it->center() - segment_centers[it->second];
                const double m = cell_it->measure();

                double *mom = &moments[it->second * n_moments];
                mom[0] += m;
                mom[1] += m * r[0];
                mom[2] += m * r[1];
                mom[3] += m * r[0] * r[0];
                mom[4] += m * r[1] * r[1];
                mom[5] += m * r[0] * r[1];
              }
          }

      const MPI_Comm comm =
        this->matrix_free.get_dof_handler().get_mpi_communicator();
      MPI_Allreduce(MPI_IN_PLACE,
                    moments.data(),
                    moments.size(),
                    MPI_DOUBLE,
                    MPI_SUM,
                    comm);

      ConditionalOStream pcout(std::cout,
                               Utilities::MPI::this_mpi_process(comm) == 0);

      // Largest segment of each grain
      std::map<unsigned int, unsigned int> largest;
      for (const auto &[key, idx] : slot)
        {
          const auto cur = largest.find(key.first);
          if (cur == largest.end() ||
              moments[idx * n_moments] > moments[cur->second * n_moments])
            largest[key.first] = idx;
        }

      for (const auto &[grain_id, idx] : largest)
        {
          const double *mom = &moments[idx * n_moments];
          const double  M   = mom[0];
          if (M <= 0.)
            continue;

          const double mx  = mom[1] / M;
          const double my  = mom[2] / M;
          const double Cxx = mom[3] / M - mx * mx;
          const double Cyy = mom[4] / M - my * my;
          const double Cxy = mom[5] / M - mx * my;

          const double diff = Cxx - Cyy;
          const double dev  = std::sqrt(diff * diff + 4. * Cxy * Cxy);
          const double tr   = Cxx + Cyy;

          double cos2phi = 1., sin2phi = 0.; // fallback: x-axis
          if (dev > 1e-12 * tr)
            {
              cos2phi = diff / dev;
              sin2phi = 2. * Cxy / dev;
            }

          preferred_directions[grain_id] = std::make_pair(cos2phi, sin2phi);

          // Aspect ratio sqrt(lambda_max / lambda_min) of the covariance
          const double lmax   = 0.5 * (tr + dev);
          const double lmin   = std::max(0.5 * (tr - dev), 1e-300);
          const double aspect = std::sqrt(lmax / lmin);

          pcout << "Abnormal grain " << grain_id << ": preferred direction = "
                << 0.5 * std::atan2(sin2phi, cos2phi) * 180. / numbers::PI
                << " deg (aspect ratio " << aspect << ")";
          if (aspect < 1.05)
            pcout << " - WARNING: nearly circular, direction poorly defined";
          pcout << std::endl;
        }

      directions_initialized = true;
    }

    template <int n_comp, int n_grains>
    void
    do_add_data_vectors_kernel(DataOut<dim>                &data_out,
                               const BlockVectorType       &vec,
                               const std::set<std::string> &fields_list) const
    {
      // Possible output options
      enum OutputFields
      {
        FieldBnds,
        FieldGb,
        FieldF,
        FieldDf,
        FieldD2f,
        FieldL
      };

      constexpr unsigned int n_data_variants = 6;

      const std::array<std::tuple<std::string, OutputFields, unsigned int>,
                       n_data_variants>
        possible_entries = {{{"bnds", FieldBnds, 1},
                             {"gb", FieldGb, 1},
                             {"energy", FieldF, 1},
                             {"df", FieldD2f, n_grains},
                             {"d2f", FieldD2f, n_grains * (n_grains - 1) / 2},
                             {"L", FieldL, 1}}};

      // Get active entries to output
      const auto [entries_mask, n_entries] =
        this->get_vector_output_entries_mask(possible_entries, fields_list);

      if (n_entries == 0)
        return;

      std::vector<VectorType> data_vectors(n_entries);

      for (auto &data_vector : data_vectors)
        this->matrix_free.initialize_dof_vector(data_vector, this->dof_index);

      FECellIntegrator<dim, n_comp, Number, VectorizedArrayType> fe_eval_all(
        this->matrix_free, this->dof_index);
      FECellIntegrator<dim, 1, Number, VectorizedArrayType> fe_eval(
        this->matrix_free, this->dof_index);

      MatrixFreeOperators::
        CellwiseInverseMassMatrix<dim, -1, 1, Number, VectorizedArrayType>
          inverse_mass_matrix(fe_eval);

      AlignedVector<VectorizedArrayType> buffer(fe_eval.n_q_points * n_entries);

      vec.update_ghost_values();

      std::vector<VectorizedArrayType> temp(n_entries);

      for (unsigned int cell = 0; cell < this->matrix_free.n_cell_batches();
           ++cell)
        {
          fe_eval.reinit(cell);

          fe_eval_all.reinit(cell);
          fe_eval_all.read_dof_values_plain(vec);
          fe_eval_all.evaluate(EvaluationFlags::values |
                               EvaluationFlags::gradients);

          for (unsigned int q = 0; q < fe_eval.n_q_points; ++q)
            {
              const auto etas      = fe_eval_all.get_value(q);
              const auto etas_grad = fe_eval_all.get_gradient(q);

              unsigned int counter = 0;

              if (entries_mask[FieldBnds])
                temp[counter++] = PowerHelper<n_grains, 2>::power_sum(etas);

              if (entries_mask[FieldGb])
                {
                  VectorizedArrayType etaijSum = 0.0;
                  for (unsigned int i = 0; i < n_grains; ++i)
                    for (unsigned int j = 0; j < i; ++j)
                      etaijSum += etas[i] * etas[j];

                  temp[counter++] = etaijSum;
                }

              const auto free_energy_eval =
                free_energy.template eval<EnergyAll, n_grains>(etas);

              if (entries_mask[FieldF])
                temp[counter++] = free_energy_eval.f();

              if (entries_mask[FieldDf])
                for (unsigned int ig = 0; ig < n_grains; ++ig)
                  temp[counter++] = free_energy_eval.df_detai(etas[ig]);

              if (entries_mask[FieldD2f])
                for (unsigned int ig = 0; ig < n_grains; ++ig)
                  for (unsigned int jg = ig + 1; jg < n_grains; ++jg)
                    temp[counter++] =
                      free_energy_eval.d2f_detaidetaj(etas[ig], etas[jg]);

              if (entries_mask[FieldL])
                {
                  const auto         &mobility = this->data.get_mobility();
                  const double        L_nn     = mobility.Lgb_normal_normal();
                  const double        L_na     = mobility.Lgb_normal_abnormal();
                  const double        L_aa = mobility.Lgb_abnormal_abnormal();
                  VectorizedArrayType L;
                  std::tie(L, std::ignore, std::ignore) =
                    compute_L_and_dL<n_grains>(
                      cell, etas, etas_grad, L_nn, L_na, L_aa);
                  temp[counter++] = L;
                }

              for (unsigned int c = 0; c < n_entries; ++c)
                buffer[c * fe_eval.n_q_points + q] = temp[c];
            }

          for (unsigned int c = 0; c < n_entries; ++c)
            {
              inverse_mass_matrix.transform_from_q_points_to_basis(
                1,
                buffer.data() + c * fe_eval.n_q_points,
                fe_eval.begin_dof_values());

              fe_eval.set_dof_values_plain(data_vectors[c]);
            }
        }

      // TODO: remove once FEEvaluation::set_dof_values_plain()
      // sets the values of constrainging DoFs in the case of PBC
      for (unsigned int c = 0; c < n_entries; ++c)
        this->constraints.distribute(data_vectors[c]);

      vec.zero_out_ghost_values();

      // Write names of fields
      std::vector<std::string> names;
      if (entries_mask[FieldBnds])
        names.push_back("bnds");

      if (entries_mask[FieldGb])
        names.push_back("gb");

      if (entries_mask[FieldF])
        names.push_back("f");

      if (entries_mask[FieldD2f])
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          names.push_back("df_deta" + std::to_string(ig));

      if (entries_mask[FieldD2f])
        for (unsigned int ig = 0; ig < n_grains; ++ig)
          {
            names.push_back("d2f_deta" + std::to_string(ig) + "2");

            for (unsigned int jg = ig + 1; jg < n_grains; ++jg)
              names.push_back("d2f_deta" + std::to_string(ig) + "deta" +
                              std::to_string(jg));
          }

      if (entries_mask[FieldL])
        names.push_back("L");

      // Add data to output
      for (unsigned int c = 0; c < n_entries; ++c)
        data_out.add_data_vector(data_vectors[c], names[c]);
    }

    unsigned int
    n_components() const override
    {
      return this->data.n_components();
    }

    unsigned int
    n_grains() const
    {
      return this->data.n_components();
    }

    static constexpr unsigned int
    n_grains_to_n_components(const unsigned int n_grains)
    {
      return n_grains;
    }

    virtual EquationType
    equation_type(const unsigned int component) const override
    {
      (void)component;
      return EquationType::TimeDependent;
    }

    static constexpr unsigned int
    n_min_possible_components()
    {
      return 1;
    }

    template <int with_time_derivative>
    void
    evaluate_nonlinear_residual(
      BlockVectorType       &dst,
      const BlockVectorType &src,
      const std::function<void(const unsigned int, const unsigned int)>
        pre_operation = {},
      const std::function<void(const unsigned int, const unsigned int)>
        post_operation = {}) const
    {
      MyScope scope(this->timer,
                    "sintering_op::nonlinear_residual",
                    this->do_timing);

      std::function<void(const unsigned int, const unsigned int)>
        pre_operation_to_be_used = pre_operation;

      if (!pre_operation)
        // no pre-function is given -> attach function to clear dst vector
        pre_operation_to_be_used = [&](const auto start_range,
                                       const auto end_range) {
          for (unsigned int b = 0; b < internal::n_blocks(dst); ++b)

            std::memset(internal::block(dst, b).begin() + start_range,
                        0,
                        sizeof(Number) * (end_range - start_range));
        };

#define OPERATION(c, d)                                           \
  MyMatrixFreeTools::cell_loop_wrapper(                           \
    this->matrix_free,                                            \
    &AnisotropicGrainGrowthOperator::                             \
      do_evaluate_nonlinear_residual<c, d, with_time_derivative>, \
    this,                                                         \
    dst,                                                          \
    src,                                                          \
    pre_operation_to_be_used,                                     \
    post_operation);
      EXPAND_OPERATIONS(OPERATION);
#undef OPERATION
    }

    template <int n_comp, int n_grains, typename FECellIntegratorType>
    void
    do_vmult_kernel(FECellIntegratorType &phi) const
    {
      AssertDimension(n_comp, n_grains);

      const unsigned int cell = phi.get_current_cell_index();

      const auto &nonlinear_values    = this->data.get_nonlinear_values();
      const auto &nonlinear_gradients = this->data.get_nonlinear_gradients();

      const auto &free_energy = this->free_energy;
      const auto &mobility    = this->data.get_mobility();
      const auto &kappa_p     = this->data.kappa_p;
      const auto  weight      = this->data.time_data.get_primary_weight();

      const double L_nn = mobility.Lgb_normal_normal();
      const double L_na = mobility.Lgb_normal_abnormal();
      const double L_aa = mobility.Lgb_abnormal_abnormal();

      for (unsigned int q = 0; q < phi.n_q_points; ++q)
        {
          typename FECellIntegratorType::value_type    value_result;
          typename FECellIntegratorType::gradient_type gradient_result;

          const auto  value        = phi.get_value(q);
          const auto  gradient     = phi.get_gradient(q);
          const auto &lin_value    = nonlinear_values[cell][q];
          const auto &lin_gradient = nonlinear_gradients[cell][q];

          auto [L, dL, dL_dgrad] = compute_L_and_dL<n_grains>(
            cell, lin_value, lin_gradient, L_nn, L_na, L_aa);

          const auto free_energy_eval =
            free_energy.template eval<EnergySecond, n_grains>(lin_value);

          // process eta rows
          for (unsigned int ig = 0; ig < n_grains; ++ig)
            {
              value_result[ig] +=
                value[ig] * weight +
                L * free_energy_eval.d2f_detai2(lin_value[ig]) * value[ig] +
                dL[ig] * free_energy_eval.df_detai(lin_value[ig]) * value[ig] +
                dL_dgrad[ig] * gradient[ig] *
                  free_energy_eval.df_detai(lin_value[ig]);

              gradient_result[ig] =
                L * kappa_p * gradient[ig] +
                dL[ig] * kappa_p * lin_gradient[ig] * value[ig] +
                kappa_p * lin_gradient[ig] * (dL_dgrad[ig] * gradient[ig]);


              for (unsigned int jg = 0; jg < ig; ++jg)
                {
                  const auto d2f_detaidetaj =
                    free_energy_eval.d2f_detaidetaj(lin_value[ig],
                                                    lin_value[jg]);

                  value_result[ig] +=
                    L * d2f_detaidetaj * value[jg] +
                    dL[jg] * free_energy_eval.df_detai(lin_value[ig]) *
                      value[jg] +
                    dL_dgrad[jg] * free_energy_eval.df_detai(lin_value[ig]) *
                      gradient[jg];
                  gradient_result[ig] +=
                    dL[jg] * kappa_p * lin_gradient[ig] * value[jg] +
                    kappa_p * lin_gradient[ig] * (dL_dgrad[jg] * gradient[jg]);
                  value_result[jg] +=
                    L * d2f_detaidetaj * value[ig] +
                    dL[ig] * free_energy_eval.df_detai(lin_value[jg]) *
                      value[ig] +
                    dL_dgrad[ig] * gradient[ig] *
                      free_energy_eval.df_detai(lin_value[jg]);
                  gradient_result[jg] +=
                    dL[ig] * kappa_p * lin_gradient[jg] * value[ig] +
                    kappa_p * lin_gradient[jg] * (dL_dgrad[ig] * gradient[ig]);
                }
            }

          phi.submit_value(value_result, q);
          phi.submit_gradient(gradient_result, q);
        }
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ch(
      const unsigned int cell,
      const unsigned int q,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ac(
      const unsigned int cell,
      const unsigned int q,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    template <typename FECellIntegratorType>
    void
    precondition_advection_ac(
      const unsigned int cell,
      const unsigned int q,
      const unsigned int igrain,
      const AdvectionVelocityData<dim, Number, VectorizedArrayType>
                                                             &advection_data,
      const SinteringNonLinearData<dim, VectorizedArrayType> &nonlinear_data,
      const FECellIntegratorType                             &phi,
      typename FECellIntegratorType::value_type              &value_result,
      typename FECellIntegratorType::gradient_type &gradient_result) const
    {
      (void)cell;
      (void)q;
      (void)igrain;
      (void)advection_data;
      (void)nonlinear_data;
      (void)phi;
      (void)value_result;
      (void)gradient_result;
    }

    /* Build scalar quantities to compute */
    auto
    build_domain_quantities_evaluators(
      const std::vector<std::string> &labels) const
    {
      using QuantityCallback = std::function<
        VectorizedArrayType(const VectorizedArrayType *,
                            const Tensor<1, dim, VectorizedArrayType> *)>;

      std::vector<std::string>      q_labels;
      std::vector<QuantityCallback> q_evaluators;

      for (const auto &qty : labels)
        {
          if (qty == "gb_area")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                VectorizedArrayType eta_ij_sum = 0.0;
                for (unsigned int i = 0; i < data.n_grains(); ++i)
                  for (unsigned int j = i + 1; j < data.n_grains(); ++j)
                    eta_ij_sum += value[i] * value[j];

                return eta_ij_sum;
              });
          else if (qty == "avg_grain_size")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                VectorizedArrayType eta_i2_sum = 0.0;
                for (unsigned int i = 0; i < data.n_grains(); ++i)
                  eta_i2_sum += value[i] * value[i];

                return eta_i2_sum;
              });
          else if (qty == "free_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                VectorizedArrayType energy(0.0);

                for (unsigned int ig = 0; ig < data.n_grains(); ++ig)
                  energy += gradient[ig].norm_square();

                energy *= 0.5 * data.kappa_p;

                const auto free_energy_eval =
                  free_energy.template eval<EnergyZero>(value, data.n_grains());

                energy += free_energy_eval.f();

                return energy;
              });
          else if (qty == "bulk_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)gradient;

                const auto free_energy_eval =
                  free_energy.template eval<EnergyZero>(value, data.n_grains());

                return free_energy_eval.f();
              });
          else if (qty == "interface_energy")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)value;

                VectorizedArrayType energy(0.0);

                for (unsigned int ig = 0; ig < data.n_grains(); ++ig)
                  energy += gradient[ig].norm_square();
                energy *= 0.5 * data.kappa_p;

                return energy;
              });
          else if (qty == "order_params")
            for (unsigned int i = 0; i < MAX_SINTERING_GRAINS; ++i)
              {
                // The number of order parameters can vary so we will output the
                // maximum number of them. The unused order parameters will be
                // simply filled with zeros.
                q_labels.push_back("op_" + std::to_string(i));

                q_evaluators.emplace_back(
                  [this,
                   i](const VectorizedArrayType                 *value,
                      const Tensor<1, dim, VectorizedArrayType> *gradient) {
                    (void)gradient;

                    return i < data.n_grains() ? value[i] : 0.;
                  });
              }
          else if (qty == "control_vol")
            q_evaluators.emplace_back(
              [this](const VectorizedArrayType                 *value,
                     const Tensor<1, dim, VectorizedArrayType> *gradient) {
                (void)value;
                (void)gradient;

                return VectorizedArrayType(1.);
              });
          else
            AssertThrow(false,
                        ExcMessage("Invalid domain integral provided: " + qty));

          if (qty != "order_params")
            q_labels.push_back(qty);
        }

      AssertDimension(q_labels.size(), q_evaluators.size());

      return std::make_tuple(q_labels, q_evaluators);
    }

    const GrainGrowthFreeEnergy<VectorizedArrayType> &
    get_free_energy() const
    {
      return free_energy;
    }

  private:
    // Regularization of the weight denominator, tune between 1e-4 and 1e-2
    static constexpr double L_regularization = 1e-6;

    /* Orientation factor A = 1 + d_L cos(2(theta - phi)) of a boundary
     * with (unnormalized) normal g = grad(eta_i) - grad(eta_j), the same GB
     * normal used by unit_vector(eta_grad_diff) in the tensorial mobility
     * (mobility.h). Uses
     *   cos(2 theta) = (gx^2 - gy^2)/|g|^2,  sin(2 theta) = 2 gx gy/|g|^2
     * so no trigonometric functions are evaluated per quadrature point. The
     * preferred direction enters as (cos 2phi, sin 2phi), which may vary per
     * SIMD lane; (0, 0) means no preferred direction, i.e. A = 1. The
     * masked 1/|g|^2 comes from unit_vector_filter_2() (base/tensor.h), which
     * returns 0 where |g|^2 vanishes, giving A = 1 and dA/dg = 0 there. In 3D
     * |g| includes the z-component, so normals along z get A = 1. */
    DEAL_II_ALWAYS_INLINE
    std::pair<VectorizedArrayType, Tensor<1, dim, VectorizedArrayType>>
    compute_orientation_factor(const Tensor<1, dim, VectorizedArrayType> &g,
                               const VectorizedArrayType &cos2phi,
                               const VectorizedArrayType &sin2phi) const
    {
      static_assert(dim >= 2, "Orientation dependence requires dim >= 2");

      const auto gx = g[0];
      const auto gy = g[1];

      // Masked 1/|g|^2, zero where the GB normal is undefined
      const VectorizedArrayType inv_s = hpsint::unit_vector_filter_2(g);

      // c = cos(2(theta - phi))
      const auto c =
        ((gx * gx - gy * gy) * cos2phi + 2. * gx * gy * sin2phi) * inv_s;

      Tensor<1, dim, VectorizedArrayType> dc;
      dc[0] =
        (2. * gx * cos2phi + 2. * gy * sin2phi) * inv_s - 2. * c * gx * inv_s;
      dc[1] =
        (-2. * gy * cos2phi + 2. * gx * sin2phi) * inv_s - 2. * c * gy * inv_s;
      for (unsigned int d = 2; d < dim; ++d)
        dc[d] = -2. * c * g[d] * inv_s;

      return std::make_pair(1. + gb_angle_anisotropy_strength * c,
                            gb_angle_anisotropy_strength * dc);
    }

    template <int n_grains, typename EtaType, typename EtaGradType>
    DEAL_II_ALWAYS_INLINE auto
    compute_L_and_dL(const unsigned int cell,
                     const EtaType     &eta,
                     const EtaGradType &eta_grad,
                     const double       L_nn,
                     const double       L_na,
                     const double       L_aa) const
    {
      Assert(grain_types.size(0) == this->matrix_free.n_cell_batches() &&
               grain_types.size(1) == n_grains,
             ExcMessage("Grain types are outdated, call update_grain_types()"));

      const bool with_orientation = (gb_angle_anisotropy_strength != 0.);

      VectorizedArrayType                                       L = 0.;
      std::array<VectorizedArrayType, n_grains>                 dL;
      std::array<Tensor<1, dim, VectorizedArrayType>, n_grains> dL_dgrad;
      dL_dgrad.fill(Tensor<1, dim, VectorizedArrayType>());

      VectorizedArrayType                       N = 0., D = 0.;
      std::array<VectorizedArrayType, n_grains> dN, dD;
      dN.fill(VectorizedArrayType(0.));
      dD.fill(VectorizedArrayType(0.));

      for (unsigned int i = 0; i < n_grains; ++i)
        for (unsigned int j = i + 1; j < n_grains; ++j)
          {
            const auto &ti = grain_types[cell][i];
            const auto &tj = grain_types[cell][j];

            const auto L_ij_type = L_nn + (L_na - L_nn) * (ti + tj) +
                                   (L_aa - 2. * L_na + L_nn) * ti * tj;

            const auto ei2 = eta[i] * eta[i];
            const auto ej2 = eta[j] * eta[j];
            const auto w   = ei2 * ej2;

            VectorizedArrayType L_ij = L_ij_type;

            if (with_orientation)
              {
                // Boundary normal of the i-j pair
                const Tensor<1, dim, VectorizedArrayType> g =
                  eta_grad[i] - eta_grad[j];

                // Preferred direction of the pair (per SIMD lane):
                //   abnormal-normal   -> direction of the abnormal grain
                //   abnormal-abnormal -> mean of both (in 2phi space)
                //   normal-normal     -> (0, 0), i.e. isotropic (A = 1)
                // const auto avg = 1. - 0.5 * ti * tj;
                const auto avg = ti + tj - 2. * ti * tj;
                const auto cos2phi =
                  (ti * grain_cos2phi[cell][i] + tj * grain_cos2phi[cell][j]) *
                  avg;
                const auto sin2phi =
                  (ti * grain_sin2phi[cell][i] + tj * grain_sin2phi[cell][j]) *
                  avg;

                const auto [A, dA_dg] =
                  compute_orientation_factor(g, cos2phi, sin2phi);

                L_ij = L_ij_type * A;

                // d(N)/d(grad eta_i) = +w L_type dA/dg, d/d(grad eta_j)
                // = -w L_type dA/dg
                const auto dN_dg = (w * L_ij_type) * dA_dg;
                dL_dgrad[i] += dN_dg;
                dL_dgrad[j] -= dN_dg;
              }

            N += L_ij * w;
            D += w;

            dN[i] += 2. * eta[i] * ej2 * L_ij;
            dN[j] += 2. * eta[j] * ei2 * L_ij;
            dD[i] += 2. * eta[i] * ej2;
            dD[j] += 2. * eta[j] * ei2;
          }

      const VectorizedArrayType inv = 1. / (D + L_regularization);

      L = (N + L_nn * L_regularization) * inv;
      // L = N * inv;

      for (unsigned int k = 0; k < n_grains; ++k)
        {
          dL[k] = (dN[k] - L * dD[k]) * inv;
          dL_dgrad[k] *= inv;
        }
      return std::make_tuple(L, dL, dL_dgrad);
    }

    template <int n_comp, int n_grains, int with_time_derivative>
    void
    do_evaluate_nonlinear_residual(
      const MatrixFree<dim, Number, VectorizedArrayType> &matrix_free,
      BlockVectorType                                    &dst,
      const BlockVectorType                              &src,
      const std::pair<unsigned int, unsigned int>        &range) const
    {
      AssertDimension(n_comp, n_grains);

      FECellIntegrator<dim, n_comp, Number, VectorizedArrayType> phi(
        matrix_free, this->dof_index);

      TimeIntegration::TimeCellIntegrator time_phi(
        phi,
        this->data.time_data.get_weights().begin(),
        this->data.time_data.get_weights().end());

      const auto &mobility = this->data.get_mobility();
      const auto &kappa_p  = this->data.kappa_p;
      const auto &order    = this->data.time_data.get_order();

      const double L_nn = mobility.Lgb_normal_normal();
      const double L_na = mobility.Lgb_normal_abnormal();
      const double L_aa = mobility.Lgb_abnormal_abnormal();

      const auto old_solutions = this->history.get_old_solutions();

      for (auto cell = range.first; cell < range.second; ++cell)
        {
          phi.reinit(cell);
          phi.gather_evaluate(src,
                              EvaluationFlags::EvaluationFlags::values |
                                EvaluationFlags::EvaluationFlags::gradients);

          if (with_time_derivative)
            for (unsigned int i = 0; i < order; ++i)
              {
                time_phi[i].reinit(cell);
                time_phi[i].read_dof_values_plain(*old_solutions[i]);
                time_phi[i].evaluate(EvaluationFlags::EvaluationFlags::values);
              }

          for (unsigned int q = 0; q < phi.n_q_points; ++q)
            {
              const auto etas      = phi.get_value(q);
              const auto etas_grad = phi.get_gradient(q);

              // L is computed based on contribution of each grain pair at the
              // quadrature pointbased on L_nn, L_na, and L_aa
              VectorizedArrayType L;
              std::tie(L, std::ignore, std::ignore) =
                compute_L_and_dL<n_grains>(
                  cell, etas, etas_grad, L_nn, L_na, L_aa);

              const auto free_energy_eval =
                free_energy.template eval<EnergyFirst, n_grains>(etas);

              typename FECellIntegrator<dim,
                                        n_comp,
                                        Number,
                                        VectorizedArrayType>::value_type
                value_result;
              typename FECellIntegrator<dim,
                                        n_comp,
                                        Number,
                                        VectorizedArrayType>::gradient_type
                gradient_result;

              // AC equations, grad(L) term neglected
              for (unsigned int ig = 0; ig < n_grains; ++ig)
                {
                  value_result[ig] = L * free_energy_eval.df_detai(etas[ig]);

                  if (with_time_derivative)
                    TimeIntegration::compute_time_derivative(
                      value_result[ig], etas, time_phi, ig, q);

                  gradient_result[ig] = L * kappa_p * etas_grad[ig];
                }

              phi.submit_value(value_result, q);
              phi.submit_gradient(gradient_result, q);
            }
          phi.integrate_scatter(EvaluationFlags::EvaluationFlags::values |
                                  EvaluationFlags::EvaluationFlags::gradients,
                                dst);
        }
    }

  protected:
    const GrainGrowthFreeEnergy<VectorizedArrayType>         free_energy;
    const SinteringOperatorData<dim, VectorizedArrayType>   &data;
    const TimeIntegration::SolutionHistory<BlockVectorType> &history;

    // [cell batch][order parameter], lane value 1 = abnormal grain
    Table<2, VectorizedArrayType> grain_types;

    double gb_angle_anisotropy_strength;

    // Constant preferred direction (cos 2phi, sin 2phi) per abnormal grain
    // id, determined once by compute_preferred_directions()
    std::map<unsigned int, std::pair<double, double>> preferred_directions;
    bool directions_initialized = false;

    // [cell batch][order parameter]: cos(2 phi) and sin(2 phi) of the
    // preferred direction of the grain, 0 for normal grains
    Table<2, VectorizedArrayType> grain_cos2phi;
    Table<2, VectorizedArrayType> grain_sin2phi;
  };
} // namespace Sintering
