#include "asgard.hpp"

#include "asgard_test_macros.hpp"

using namespace asgard;

using P = asgard::default_precision;

template<typename T>
class own_ptr {
public:
    own_ptr() = default;
    own_ptr(T *p) : data_(p) {}

    ~own_ptr() {
        if (data_ != nullptr)
          delete[] data_;
    }

    own_ptr(own_ptr const &) = delete;

    T& operator[] (size_t i) { return data_[i]; }
    T const& operator[] (size_t i) const { return data_[i]; }

    operator T * () { return data_; }
    operator T const * () const { return data_; }
private:
    T *data_ = nullptr;
};

template<typename T>
class alias_ptr {
public:
    alias_ptr() = default;
    alias_ptr(T *p) : data_(p) {}
    alias_ptr(own_ptr<T> &own) : data_(own) {}

    T& operator[] (size_t i) { return data_[i]; }
    T const& operator[] (size_t i) const { return data_[i]; }

    alias_ptr& operator = (own_ptr<T> &own) { data_ = own; }

    operator T * () { return data_; }
    operator T const * () const { return data_; }
private:
    T *data_ = nullptr;
};





struct wfoo1 {
  void foo() { std::cout << "wfoo1\n"; }
};
struct wfoo2 {
  int foo() { std::cout << "wfoo2\n"; return 0; }
  //void foo() { std::cout << "wfoo2\n"; }
};
struct nofoo {
  void bar() { std::cout << "nofoo\n"; }
};

template<typename T, typename = void>
struct has_foo_ : std::false_type {};

template<typename T>
struct has_foo_<T,
                std::enable_if_t<
                    std::is_same_v< decltype(std::declval<T>().foo()), void >
                    or std::is_same_v< decltype(std::declval<T>().foo()), int >
                    >> : std::true_type
{
  using tt = decltype(std::declval<T>().foo());
};

template<typename T>
bool constexpr has_foo = has_foo_<T>::value;

template<typename T>
void call_foobar(T arg) {
  if constexpr (has_foo<T>)
    arg.foo();
  else
    arg.bar();
}

void if_has_method() {
  call_foobar(wfoo1{});
  call_foobar(wfoo2{});
  call_foobar(nofoo{});
}

namespace scratch {

  struct scratch_space {
    scratch_space() {
      all_data_.push_back(std::vector<std::byte>{1024});
      pcurrent = all_data_.front().data();

      current_capacity = initial_size;
    }

    static size_t constexpr initial_size = 1024;

    std::vector<std::vector<std::byte>> all_data_;

    std::byte *pcurrent = nullptr;

    size_t current_capacity  = 0;
    size_t current_size      = 0;

    template<typename T, typename... Args>
    T *make(Args... the_args) {
      auto make_pntr_ = [&]() -> T *
        {
          T* result = new (pcurrent) T(the_args...);
          current_size = pcurrent - all_data_.back().data();
          pcurrent = reinterpret_cast<std::byte *>(result) + sizeof(T);
          return result;
        };
      size_t const needed = sizeof(T) + alignof(T);
      if (current_size + needed < current_capacity) {
        return make_pntr_();
      } else {
        if (needed < current_capacity) {
          expand_();
          return make_pntr_();
        } else {
          all_data_.push_back(std::vector<std::byte>{needed});
          return new (all_data_.back().data()) T(the_args...);;
        }
      }
    }

    template<typename T>
    T *make_arr(size_t num) {
      auto make_arr_ = [&]() -> T *
        {
          T* result = new (pcurrent) T[num];
          current_size = pcurrent - all_data_.back().data();
          pcurrent = reinterpret_cast<std::byte *>(result) + sizeof(T) * num;
          return result;
        };
      size_t const needed = sizeof(T) * num + alignof(T);
      if (current_size + needed < current_capacity) {
        return make_arr_();
      } else {
        if (needed < current_capacity) {
          expand_();
          return make_arr_();
        } else {
          all_data_.push_back(std::vector<std::byte>{needed});
          return new (all_data_.back().data()) T[num];
        }
      }
    }

    template<typename T>
    T *make_init_arr(size_t num) {
      auto make_arr_ = [&]() -> T *
        {
          T* result = new (pcurrent) T[num]();
          current_size = pcurrent - all_data_.back().data();
          pcurrent = reinterpret_cast<std::byte *>(result) + sizeof(T) * num;
          return result;
        };
      size_t const needed = sizeof(T) * num + alignof(T);
      if (current_size + needed < current_capacity) {
        return make_arr_();
      } else {
        if (needed < current_capacity) {
          expand_();
          return make_arr_();
        } else {
          all_data_.push_back(std::vector<std::byte>{needed});
          return new (all_data_.back().data()) T[num];
        }
      }
    }

    void clear() {
      if (all_data_.size() > 1) {
        size_t const usage = std::accumulate(all_data_.begin(), all_data_.end(), size_t{0},
                                             [](size_t c, auto const &vec) -> size_t { return c + vec.size(); });
        all_data_.clear();
        all_data_.push_back(std::vector<std::byte>{usage});
      }
      current_capacity = all_data_.front().size();
      pcurrent = all_data_.front().data();
      current_size = 0;
    }

    void expand_() {
      all_data_.push_back(std::vector<std::byte>{all_data_.front().size()});
      pcurrent = all_data_.back().data();
      std::cout << "expanding scratch\n";
    }

  };

  std::optional<scratch_space> space_;

  void init() { space_.emplace(); }

  template<typename T, typename... Args>
  T *make_ptr(Args... the_args) {
    return space_->make<T>(the_args...);
  }

  template<typename T, typename... Args>
  T &make(Args... the_args) {
    return *space_->make<T>(the_args...);
  }

  template<typename T>
  T *make_arr(size_t num) {
    return space_->make_arr<T>(num);
  }

  template<typename T>
  T *make_init_arr(size_t num) {
    return space_->make_init_arr<T>(num);
  }

  void clear() { space_->clear(); }

}

struct composite
{
  composite() {
    vec = scratch::make_arr<double>(5);
    vv = scratch::make_arr<float>(2);
  }

  double x = 0, y = 1;
  double *vec = nullptr;
  float *vv = nullptr;

  void print() {
    std::cout << " composite \n";
  }


};


int main(int argc, char **argv)
{
  std::ignore = argc;
  std::ignore = argv;

  // if_has_method();

  own_ptr<double> o = new double[10];

  o[0] = 10;
  o[1] = 11;

  alias_ptr<double> l = o;

  std::cout << l[0] << "   " << l[1] << '\n';

  double const dd = 2.0;
  double const dx = std::sqrt(dd);

  struct {
    double d;
    double x;
    double operator() (double s) const { return d * s + x; }
  } f{dd, dx};

  std::cout << f(3.0) << '\n';


  return 0;

  scratch::init();

  double *pd = scratch::make_ptr<double>(1);
  std::cout << " double = " << *pd << '\n';

  auto &d = scratch::make<double>(2);
  std::cout << " double-ref = " << d << '\n';

  auto &arr = scratch::make<std::array<double, 10>>();
  arr.fill(30);
  for (auto v : arr) std::cout << v << "  ";
  std::cout << '\n';

  size_t n = 40;
  auto a = scratch::make_arr<double>(n);
  for (size_t i = 0; i < n; i++)
    a[i] = i + 1;

  for (size_t i = 0; i < n; i++)
    std::cout << a[i] << "  ";
  std::cout << '\n';

  n = 10;
  auto b = scratch::make_init_arr<float>(n);
  for (size_t i = 0; i < n; i++)
    std::cout << b[i] << "  ";
  std::cout << '\n';

  std::cout << "  ==== NEW FRAME ====\n";

  std::vector<double *> vecs;
  for (int s = 0; s < 10; s++)
    vecs.push_back( scratch::make_arr<double>(512) );

  scratch::clear();
  vecs.clear();
  std::cout << "  ==== NEW FRAME ====\n";

  for (int s = 0; s < 20; s++)
    vecs.push_back( scratch::make_arr<double>(120) );

  double *p = vecs.back();
  for (int i = 0; i < 64; i++) p[i] = 1.0;

  scratch::clear();
  vecs.clear();
  std::cout << "  ==== NEW FRAME ====\n";

  for (int s = 0; s < 10; s++)
    vecs.push_back( scratch::make_arr<double>(120) );

  p = vecs.back();
  for (int i = 0; i < 64; i++) p[i] = 1.0;

  auto *vv = scratch::make_arr<composite>(20);
  std::ignore = vv;

  std::cout << "  ==== END ====\n";

  // keep this file clean for each PR
  // allows someone to easily come here, dump code and start playing
  // this is good for prototyping and quick-testing features/behavior
  return 0;
}
