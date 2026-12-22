#pragma once
#include "asgard_transformations.hpp"

#include "asgard_small_mats.hpp"

namespace asgard
{
// indicated whether the transform should be applied across the rows or columns
enum class tranformside {
  rows, cols
};

/*!
 * \brief Standard wavelet transform, Legendre cell-by-cell matrices to hierarchical wavelets
 *
 * The degree 0 and degree 1 do not have the up/wav matrices, those are not computed or stored.
 * Hence, this requires tdegree == -1 (general degree, not known at compile time), or degree >= 2.
 */
template<typename P, int tdegree, tranformside side>
struct wavelet_transformer
{
  wavelet_transformer(int degree, P const up[], P const wav[])
    : pdof(degree + 1), up0_(up), up1_(up + pdof * pdof), wav0_(wav), wav1_(wav + pdof * pdof)
  {
    static_assert(tdegree == -1 or tdegree >= 2);

    if constexpr (tdegree >= 0) {
      assert(degree == tdegree);
    }
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (side == tranformside::rows) {
      if constexpr (tdegree >= 0) {
        smmat::gemm_pair<tdegree + 1>(wav0_, left, wav1_, right, out);
        smmat::gemm_pair<tdegree + 1>(up0_, left, up1_, right, upper);
      } else {
        smmat::gemm_pair(pdof, wav0_, left, wav1_, right, out);
        smmat::gemm_pair(pdof, up0_, left, up1_, right, upper);
      }
    } else {
      if constexpr (tdegree >= 0) {
        smmat::gemm_pairt<tdegree + 1>(left, wav0_, right, wav1_, out);
        smmat::gemm_pairt<tdegree + 1>(left, up0_, right, up1_, upper);
      } else {
        smmat::gemm_pairt(pdof, left, wav0_, right, wav1_, out);
        smmat::gemm_pairt(pdof, left, up0_, right, up1_, upper);
      }
    }
  }

  int pdof;
  P const *up0_;
  P const *up1_;
  P const *wav0_;
  P const *wav1_;
};

//! special case, fast transform for constant basis
template<typename P, tranformside side>
struct wavelet_transformer<P, 0, side>
{
  wavelet_transformer(int degree, P const[], P const[])
  {
    assert(degree == 0);
    std::ignore = degree;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    constexpr P s = 0.5 * 1.41421356237309505;
    out[0] = -s * left[0] + s * right[0];
    upper[0] = s * left[0] + s * right[0];
  }
};
//! special case and 2x2 matrices
template<typename P, tranformside side>
struct wavelet_transformer<P, 1, side>
{
  static P constexpr is2  = hierarchy_manipulator<P>::is2;
  static P constexpr s22  = 0.5 * hierarchy_manipulator<P>::s2;
  static P constexpr is2h = 0.5 * hierarchy_manipulator<P>::is2;
  static P constexpr is64 = hierarchy_manipulator<P>::s6 / 4.0;

  wavelet_transformer(int degree, P const[], P const[])
    : h0{is2, -is64, 0, is2h}, h1{is2, is64, 0, is2h},
      w0{0, is2h, -is2, is64}, w1{0, -is2h, is2, is64}
  {
    assert(degree == 1);
    std::ignore = degree;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (side == tranformside::rows) {
      smmat::gemm_pair<2>(w0.data(), left, w1.data(), right, out);
      smmat::gemm_pair<2>(h0.data(), left, h1.data(), right, upper);
    } else {
      smmat::gemm_pairt<2>(left, w0.data(), right, w1.data(), out);
      smmat::gemm_pairt<2>(left, h0.data(), right, h1.data(), upper);
    }
  }

  std::array<P, 4> h0;
  std::array<P, 4> h1;
  std::array<P, 4> w0;
  std::array<P, 4> w1;
};

//! if degree is know at compile time, use stack-container
template<typename P, int tdegree>
struct custom_transform_container {
  using type = std::array<P, 4 * (tdegree + 1) * (tdegree + 1)>;
};
//! if the degree is not know at compile time, use heap-allocated array
template<typename P>
struct custom_transform_container<P, -1> {
  using type = std::vector<P>;
};

/*!
 * \brief Custom-unitary transform
 *
 * Given the matrix trans with sides 2 pdof by 2 pdof, reorganize the 4 blocks into a form
 * similar to the wavelet transform.
 *
 * This also works for the non-unitary transforms but only in he tranformside::row case,
 * since the row-transform does not apply transpose or inverse.
 */
template<typename P, int tdegree, tranformside side>
struct custom_unitary_transformer
{
  custom_unitary_transformer(int degree, P const trans[]) : pdof(degree + 1)
  {
    int const pdof2 = pdof * pdof;
    if constexpr (tdegree == -1) {
      mats_.resize(4 * pdof2);
    } else {
      assert(degree == tdegree);
    }

    smmat::matrix<P const> transf(2 * pdof, trans);
    smmat::matrix<P> pc0(pdof, mats_.data());
    smmat::matrix<P> pc1(pdof, mats_.data() + pdof2);
    smmat::matrix<P> pc2(pdof, mats_.data() + 2 * pdof2);
    smmat::matrix<P> pc3(pdof, mats_.data() + 3 * pdof2);
    for (int r = 0; r < pdof; r++) {
      for (int c = 0; c < pdof; c++) {
        pc0(r, c) = transf(r, c);
        pc1(r, c) = transf(r, c + pdof);
        pc2(r, c) = transf(r + pdof, c);
        pc3(r, c) = transf(r + pdof, c + pdof);
      }
    }
    up1_  = mats_.data() + pdof * pdof;
    wav0_ = mats_.data() + mats_.size() / 2;
    wav1_ = wav0_ + pdof * pdof;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (side == tranformside::rows) {
      if constexpr (tdegree >= 0) {
        smmat::gemm_pair<tdegree + 1>(wav0_, left, wav1_, right, out);
        smmat::gemm_pair<tdegree + 1>(mats_.data(), left, up1_, right, upper);
      } else {
        smmat::gemm_pair(pdof, wav0_, left, wav1_, right, out);
        smmat::gemm_pair(pdof, mats_.data(), left, up1_, right, upper);
      }
    } else {
      if constexpr (tdegree >= 0) {
        smmat::gemm_pairt<tdegree + 1>(left, wav0_, right, wav1_, out);
        smmat::gemm_pairt<tdegree + 1>(left, mats_.data(), right, up1_, upper);
      } else {
        smmat::gemm_pairt(pdof, left, wav0_, right, wav1_, out);
        smmat::gemm_pairt(pdof, left, mats_.data(), right, up1_, upper);
      }
    }
  }

  int pdof;
  typename custom_transform_container<P, tdegree>::type mats_;
  P *up1_;
  P *wav0_;
  P *wav1_;
};

/*!
 * \brief Custom-non-unitary transform
 *
 * Here, trans must be the inverse matrix of the one used in the row case.
 */
template<typename P, int tdegree>
struct custom_non_unitary_transformer
{
  custom_non_unitary_transformer(int degree, P const trans[]) : pdof(degree + 1)
  {
    int const pdof2 = pdof * pdof;
    if constexpr (tdegree == -1) {
      mats_.resize(4 * pdof2);
    } else {
      assert(degree == tdegree);
    }

    smmat::matrix<P const> transf(2 * pdof, trans);
    smmat::matrix<P> pc0(pdof, mats_.data());
    smmat::matrix<P> pc1(pdof, mats_.data() + pdof2);
    smmat::matrix<P> pc2(pdof, mats_.data() + 2 * pdof2);
    smmat::matrix<P> pc3(pdof, mats_.data() + 3 * pdof2);
    for (int r = 0; r < pdof; r++) {
      for (int c = 0; c < pdof; c++) {
        pc0(r, c) = transf(r, c);
        pc1(r, c) = transf(r + pdof, c);
        pc2(r, c) = transf(r, c + pdof);
        pc3(r, c) = transf(r + pdof, c + pdof);
      }
    }
    up1_  = mats_.data() + pdof * pdof;
    wav0_ = mats_.data() + mats_.size() / 2;
    wav1_ = wav0_ + pdof * pdof;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (tdegree >= 0) {
      smmat::gemm_pair<tdegree + 1>(left, wav0_, right, wav1_, out);
      smmat::gemm_pair<tdegree + 1>(left, mats_.data(), right, up1_, upper);
    } else {
      smmat::gemm_pair(pdof, left, wav0_, right, wav1_, out);
      smmat::gemm_pair(pdof, left, mats_.data(), right, up1_, upper);
    }
  }

  int pdof;
  typename custom_transform_container<P, tdegree>::type mats_;
  P *up1_;
  P *wav0_;
  P *wav1_;
};

} // namespace asgard
