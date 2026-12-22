#pragma once
#include "asgard_transformations.hpp"

#include "asgard_small_mats.hpp"

namespace asgard
{

template<typename P, int tdegree>
struct wavelet_transformer
{
  wavelet_transformer(int degree, P const up[], P const wav[])
    : pdof(degree + 1), up_(up), wav_(wav)
  {
    if constexpr (tdegree >= 0) {
      assert(degree == tdegree);
    }
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (tdegree >= 0) {
      smmat::gemm_pairt<tdegree + 1>(left, wav_, right, out);
      smmat::gemm_pairt<tdegree + 1>(left, up_, right, upper);
    } else {
      // std::cout << " tdegree = " << tdegree << "  pdof = " << pdof << '\n';
      smmat::gemm_pairt(pdof, left, wav_, right, out);
      smmat::gemm_pairt(pdof, left, up_, right, upper);

      // std::cout << " wav = " << *wav_ << "    " << *(wav_ + pdof * pdof) << '\n';
      // smmat::gemm_pairt(pdof, left, wav_, right, wav_ + pdof * pdof, out);
      // std::cout << " up = " << *up_ << "    " << *(up_ + pdof * pdof) << '\n';
      // smmat::gemm_pairt(pdof, left, up_, right, up_ + pdof * pdof, upper);
    }
  }

  int pdof;
  P const *up_;
  P const *wav_;
};

template<typename P>
struct wavelet_transformer<P, 0>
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

template<typename P>
struct wavelet_transformer<P, 1>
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
    smmat::gemm_pairt<2>(left, w0.data(), right, w1.data(), out);
    smmat::gemm_pairt<2>(left, h0.data(), right, h1.data(), upper);
  }

  std::array<P, 4> h0;
  std::array<P, 4> h1;
  std::array<P, 4> w0;
  std::array<P, 4> w1;
};

template<typename P, int tdegree>
struct custom_transform_container {
  using type = std::array<P, 4 * (tdegree + 1) * (tdegree + 1)>;
};

template<typename P>
struct custom_transform_container<P, -1> {
  using type = std::vector<P>;
};


template<typename P, int tdegree>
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
    wav_ = mats_.data() + mats_.size() / 2;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (tdegree >= 0) {
      smmat::gemm_pairt<tdegree + 1>(left, wav_, right, out);
      smmat::gemm_pairt<tdegree + 1>(left, mats_.data(), right, upper);
    } else {
      smmat::gemm_pairt(pdof, left, wav_, right, out);
      smmat::gemm_pairt(pdof, left, mats_.data(), right, upper);
    }
  }

  int pdof;
  typename custom_transform_container<P, tdegree>::type mats_;
  P *wav_;
};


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
    wav_ = mats_.data() + mats_.size() / 2;
  }

  void operator() (P const left[], P const right[], P out[], P upper[]) {
    if constexpr (tdegree >= 0) {
      smmat::gemm_pair<tdegree + 1>(left, wav_, right, out);
      smmat::gemm_pair<tdegree + 1>(left, mats_.data(), right, upper);
    } else {
      smmat::gemm_pair(pdof, left, wav_, right, out);
      smmat::gemm_pair(pdof, left, mats_.data(), right, upper);
    }
  }

  int pdof;
  typename custom_transform_container<P, tdegree>::type mats_;
  P *wav_;
};



} // namespace asgard
