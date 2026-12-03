// Automatic differentiation of FreeFEM scripts (forward mode, using Adept).
//
// Script usage:    paramderiv(b, c, d);
// declares real parameters b, c, d as independent variables. From then on
// every `real X` gets one shadow variable per parameter, named X_b, X_c,
// X_d, holding the derivative of X with respect to that parameter. The
// shadows are updated whenever X is declared or assigned (=, +=, -=, *=, /=).
//
// How: the grammar (lg.ypp) calls ff_ad_decl / ff_ad_assign for every real
// declaration / assignment. They wrap the ordinary statement in a node that
// also computes the tangent of the right-hand side. The tangent is obtained by
// walking the expression tree (E_F0::AdDescribe tells what each node is) with
// Adept active numbers, seeded with the shadows of the variables it reads.
#ifndef FFAD_HPP_
#define FFAD_HPP_

#include <string>
#include <vector>

// `decl` is the C_F0 just built for declaring `name`; returns it, possibly
// followed by the declarations of its shadows. `init` is null when the
// declaration has no initial value.
C_F0 ff_ad_decl(const C_F0 &decl, const char *name, aType dcltype, const C_F0 *init);
// the initial value to declare a real with: a routine call is evaluated once (see ffad.cpp)
C_F0 ff_ad_init_expr(aType dcltype, const C_F0 &init);

// `assign` is the compiled assignment `lhs op rhs`; returns it, wrapped so
// that the shadows of lhs are updated too when lhs is a differentiated real.
C_F0 ff_ad_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op);

// Registers the keywords paramderiv(...) and noderiv(...) in the language.
void ff_ad_register();

// noderiv(u, v, ...): the listed variables are constants for the differentiation. They get no
// derivative variables (or, if these exist already, nothing is ever stored in them).
bool ff_ad_noderiv(const E_F0 *var);

// For functions defined in other files (e.g. Abs): derivative rule code.
enum { FF_AD_ABS = 1 };
void ff_ad_addFn1(const void *f, int code);


// ---- used by the FEM part (ffad_fem.cpp) ----
bool ff_ad_on();                         // paramderiv(...) has been seen
int ff_ad_nparams();
std::string ff_ad_param_name(int k);
std::string ff_ad_shadow_name(const std::string &x, const std::string &p); // dXdp
int ff_ad_type_code(aType t);            // 1 double, 2 long, 0 other
// code computing d(expr)/d(param k) (a real), expr evaluated with the current stack
C_F0 ff_ad_tangent_expr(Expression expr, int rtype, int k);

int ff_ad_param_index(Expression p);     // index of a paramderiv parameter, -1 if p is not one
void ff_ad_register_fem();              // the operator X_p for finite element functions

// ---- array parameters: paramderiv(a) with `real[int] a(n);` (any size n) ----
// A real[int] parameter stands for its n elements. The derivative of a finite
// element function X with respect to it is an array X_a of n functions,
// X_a[i] = dX/da[i]. The functions get their derivatives when they are filled:
//    w[] = a;            w_a[i] is the i-th unit vector (w = a at the nodes)
//    solve ...(u,v)...   u_a[i] by one tangent solve per i (the coefficients use
//                        the derivatives of the functions they contain)
bool ff_ad_param_is_array(int k);
const E_F0 *ff_ad_param_var(int k);       // the variable expression of parameter k
// paramderiv(w[], ...): the finite element function w whose dofs are parameter k (null for a plain real[int])
const E_F0 *ff_ad_param_base(int k);
// the finite element function X if `node` is the node built for X[] (null otherwise)
const E_F0 *ff_ad_dof_base(const E_F0 *node);
// After all parameters are known: derivative variables of the finite element
// functions of the current scope declared before paramderiv.
C_F0 ff_ad_fe_existing(bool &any);
// Tangent walk: the node `fn(X)` (fn = the cast to real, dx, dy, ... applied to a
// finite element function X). `seed` is its derivative with respect to parameter
// k (for an array parameter: in the direction currently being solved), taken
// from the derivative functions of X; true if X has any, false otherwise.
bool ff_ad_fe_leaf(Stack s, const void *fn, Expression a, int k, double &seed);
// Grammar hook: res is the node built for `base[]` (the dofs of a function).
void ff_ad_note_dofs(const C_F0 &res, const C_F0 &base);
// noderiv(X): true if `var` is a finite element variable (recorded by ff_ad_fedecl)
bool ff_ad_fe_noderiv(const E_F0 *var);
bool ff_ad_is_fe_type(aType t); // a finite element function (2D, real)
// `X[] = rhs` for a finite element function X: updates the derivative functions of
// X (identity for X[] = a, copy for X[] = Y[], zero otherwise). True (and `out` set)
// if it handled the assignment.
bool ff_ad_dof_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op, C_F0 &out);

// Called by the grammar after a finite element variable `name` is declared
// (init: the initial value in `Vh name = init;`, whose derivatives X_p get).
C_F0 ff_ad_fedecl(const C_F0 &decl, const char *name, C_F0 &fespacetype, bool cplx, int dim,
                  const C_F0 *init = nullptr);
// Shadow (derivative) variable names of a finite element variable, empty if none.
const std::vector<std::string> *ff_ad_fe_shadows(const std::string &name);


// ---- derivatives of reals with respect to array parameters, integrals, routines (ffad.cpp / ffad_fem.cpp) ----
// The element of the array parameter being differentiated (the "current direction"): finite element
// leaves (X_a[curDir]) read it.
extern long ff_ad_curDir;
// Partial derivatives of a real expression f with respect to its leaves (real variables, finite element
// functions) at the current point, and their combination with the derivative of the leaves along an
// array parameter: derivative of f along element i = sum_j partial_j * seed_j(i).
class AdPointGrad {
public:
  AdPointGrad();
  ~AdPointGrad();
  void run(Stack s, Expression f);                             // evaluates the partials at the current point
  // out[i] += w * d f / d a_k[i], i < n, for the array parameter k
  void accumulate(Stack s, int k, long n, double w, double *out);
private:
  struct Impl;
  Impl *p;
  AdPointGrad(const AdPointGrad &);
  void operator=(const AdPointGrad &);
};
// If e is an integral node int2d(Th)(f): its value and, per parameter k, its derivative (one number for a
// real parameter, n for an array parameter). False if e is not an integral.
bool ff_ad_integral_tangent(Stack s, Expression e, double &value, std::vector<std::vector<double> > &tan);
// `return expr;` in a routine returning a real: records the derivatives of expr so that the caller (an
// assignment or declaration of a real) can use them. `thr` is the return statement itself.
C_F0 ff_ad_return(const C_F0 &thr, aType rtype, const C_F0 &expr);
// Bumped whenever something that tangent expressions read may have changed (assignments, tangent solves):
// lets coefficient tangents that are constant or identically zero be computed once per epoch.
extern long ff_ad_epoch;
extern long ff_ad_primalEpoch; // bumped when the values of finite element functions may have changed
extern bool ff_ad_feSeedPossible; // set when a finite element leaf with a nonzero derivative function is read
bool ff_ad_is_integral(Expression e);
// the current evaluation point (coordinates, normal, triangle): key of the per-point caches
void ff_ad_point_key(Stack s, double key[6], const void *&T);
// F(x,y) for a finite element function F (expression fe) that carries derivatives: the gradient of F at
// the point (fx, fy, if grad) and the value at the point of its derivative function for parameter k (seed;
// element ff_ad_curDir for an array parameter; k < 0: none). False if F has no derivative functions.
bool ff_ad_fe_point(Stack s, Expression fe, double x, double y, int k, bool grad, double &fx, double &fy, double &seed, double *val = nullptr);
// `X = rhs` for a finite element function X (and "="): the derivative functions of X become the interpolation of
// the derivative of rhs (real parameters). True (and `out` set) if handled.
bool ff_ad_fe_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op, C_F0 &out);
// derivative variable X_p of the real variable X for the parameter p (null if none)
Expression ff_ad_real_shadow(const E_F0 *x, int k);

#endif
