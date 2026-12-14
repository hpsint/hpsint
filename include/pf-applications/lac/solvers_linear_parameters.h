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

#include <string>

namespace LinearSolvers
{
  struct GMRESData
  {
    std::string  orthogonalization_strategy = "classical gram schmidt";
    unsigned int max_basis_size             = 30;
    bool         right_preconditioning      = false;
    bool         use_fgmres                 = false;
  };
} // namespace LinearSolvers
