// Automatic differentiation of FreeFEM scripts: see ffad.hpp.
#include <config.h>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <iostream>

#include "adept/adept.h" // before the FreeFEM headers on purpose

#include "error.hpp"
#include "AFunction.hpp"
#include "ffad.hpp"

extern ListOfTOfId tables_of_identifier; // global.cpp
extern Block *currentblock;              // lg.ypp

namespace {

using adept::adouble;

// ---------------------------------------------------------------- registry
struct Param {
  std::string name;
  const E_F0 *var;
  bool isArray = false; // a real[int]: derivatives with respect to each of its elements
  const E_F0 *base = nullptr; // paramderiv(w[]): the finite element function w whose dofs are the array
};
std::vector<Param> params;
// differentiated variable -> its shadow variables, one per parameter
std::map<const E_F0 *, std::vector<Expression> > shadows;
// the variables listed in noderiv(...): filled at compile time, so it also applies, at run time, to
// the statements compiled before the noderiv
std::unordered_set<const E_F0 *> noDeriv;
bool traceAD = (getenv("FF_AD_TRACE") != nullptr);

adept::Stack &tape() {
  static adept::Stack s;
  return s;
}
// Adept 1.0 only differentiates correctly with respect to active numbers
// created BEFORE Stack::new_recording(), so the leaves of every expression
// come from a pool created once, up front (see ff_ad_register).
const size_t poolSize = 256; // leaves per expression; the gradient array cleared at each sweep grows with it
std::vector<adouble> &pool() {
  static std::vector<adouble> p(poolSize);
  return p;
}

void warnOnce(const std::string &what) {
  static std::map<std::string, bool> seen;
  if (seen.count(what)) return;
  seen[what] = true;
  std::cerr << " paramderiv warning: " << what << " is treated as a constant (no derivative)" << std::endl;
}

std::string nodeName(const E_F0 *e) { return typeid(*e).name(); }
// warns once per node (cheap test first: this is on the path of every quadrature point)
void warnNode(const E_F0 *e) {
  static std::unordered_set<const E_F0 *> seen;
  if (!seen.insert(e).second) return;
  warnOnce("an expression (" + nodeName(e) + ")");
}
// static facts about nodes, computed once
struct VarInfo {
  char real;
  const std::vector<Expression> *sh; // its derivative variables (null: none known yet)
};
std::unordered_map<const E_F0 *, VarInfo> realVarCls;
std::unordered_map<const E_F0 *, char> callCls, hasCallCls;
bool isCallLike(const E_F0 *e) {
  std::unordered_map<const E_F0 *, char>::const_iterator it = callCls.find(e);
  if (it != callCls.end()) return it->second != 0;
  const bool r = dynamic_cast<const E_Routine *>(e) != nullptr || ff_ad_is_integral(const_cast<E_F0 *>(e));
  callCls[e] = r;
  return r;
}

// extra rules registered by other files
std::map<const void *, int> extraFn1;

// ------------------------------------------------------------ tangent walk
// What an opaque node (a call of a routine returning a real, an integral) gave when evaluated for a
// tangent: its value and, when it carries derivatives, one vector per parameter (n numbers for an
// array parameter, one for a real).
struct OpaqueRes {
  double value = 0.;
  bool has = false;
  std::vector<std::vector<double> > tan;
};
typedef std::map<const E_F0 *, OpaqueRes> OpqCache;

// where the derivative of a leaf comes from (collect mode)
struct LeafSrc {
  int kind = 0; // 0 none (constant), 1 real variable, 2 finite element function operator, 3 opaque node, 4 F(px,py)
  double px = 0., py = 0.;
  const E_F0 *lv = nullptr;
  const void *fn = nullptr;
  Expression a = nullptr;
  const OpaqueRes *ores = nullptr;
};

// derivatives recorded by the `return` statements of routines (see E_AdReturn)
std::vector<std::vector<double> > retTan;
long retSerial = 0;

typedef std::vector<std::pair<adouble *, double> > SeedVecT;
std::vector<SeedVecT *> &seedFree() {
  static std::vector<SeedVecT *> f;
  return f;
}
SeedVecT *grabSeeds() { // reused between walks: no allocation on the hot path
  std::vector<SeedVecT *> &f = seedFree();
  if (f.empty()) {
    SeedVecT *v = new SeedVecT;
    v->reserve(64);
    return v;
  }
  SeedVecT *v = f.back();
  f.pop_back();
  v->clear();
  return v;
}

struct Ctx {
  Stack s;
  int k;
  typedef std::vector<std::pair<adouble *, double> > SeedVec;
  SeedVec &seeds; // leaves (from the pool) and their seeds
  bool nonzero;
  bool posDep, seedPossible; // the walk read a value that depends on the position / a nonzero derivative function
  std::vector<LeafSrc> *srcs; // collect mode: the sources of the leaves are recorded instead of seeds
  OpqCache *opq;              // opaque nodes already evaluated
  ~Ctx() { seedFree().push_back(&seeds); }
  Ctx(const Ctx &);
  void operator=(const Ctx &);
  Ctx(Stack ss, int kk) : s(ss), k(kk), seeds(*grabSeeds()), nonzero(false), posDep(false), seedPossible(false), srcs(nullptr), opq(nullptr) {}
};

adouble *newLeaf(Ctx &c, double value, double seed, const LeafSrc *src = nullptr) {
  static adouble overflow(0.);
  if (c.seeds.size() >= poolSize) {
    warnOnce("part of an expression with more than 256 variables");
    return &overflow;
  }
  adouble *p = &pool()[c.seeds.size()];
  p->set_value(value);
  c.seeds.push_back(std::make_pair(p, seed));
  if (c.srcs) c.srcs->push_back(src ? *src : LeafSrc());
  else if (seed != 0.) c.nonzero = true;
  return p;
}

double valueOf(Stack s, Expression e, int ty) {
  AnyType v = (*e)(s);
  return ty == 2 ? (double)GetAny<long>(v) : GetAny<double>(v);
}

// value and shadow (for parameter k) of a differentiated variable
bool readVariable(Ctx &c, const E_F0 *lv, double &val, double &seed) {
  std::unordered_map<const E_F0 *, VarInfo>::iterator ic = realVarCls.find(lv);
  if (ic == realVarCls.end()) {
    const LocalVariable *v0 = dynamic_cast<const LocalVariable *>(lv);
    VarInfo vi;
    vi.real = (char)(v0 && v0->t == atype<double *>());
    vi.sh = nullptr;
    ic = realVarCls.insert(std::make_pair(lv, vi)).first;
  }
  if (!ic->second.real) return false;
  val = *GetAny<double *>((*static_cast<const LocalVariable *>(lv))(c.s));
  seed = 0.;
  if (c.srcs) return true; // collect mode: the seeds are read later
  if (!ic->second.sh) {
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = shadows.find(lv);
    if (it != shadows.end()) ic->second.sh = &it->second;
  }
  const std::vector<Expression> *sh = ic->second.sh;
  if (!sh) c.posDep = true; // a real without derivative variables may change unnoticed
  if (sh && c.k >= 0 && (size_t)c.k < sh->size() && (*sh)[c.k]) {
    if (params[c.k].isArray) { // element ff_ad_curDir of the array shadow
      KN<double> *ar = GetAny<KN<double> *>((*(*sh)[c.k])(c.s));
      seed = (ar && ff_ad_curDir >= 0 && ff_ad_curDir < (long)ar->N()) ? (*ar)[ff_ad_curDir] : 0.;
    }
    else seed = *GetAny<double *>((*(*sh)[c.k])(c.s));
  }
  return true;
}

// an opaque real node, evaluated once per tangent computation (cache in the context)
const OpaqueRes *opaqueGet(Stack s, OpqCache &cache, Expression e) {
  OpqCache::iterator it = cache.find(e);
  if (it != cache.end()) return &it->second;
  OpaqueRes r;
  if (ff_ad_integral_tangent(s, e, r.value, r.tan)) r.has = true;
  else {
    const long serial = retSerial;
    r.value = valueOf(s, e, 1);
    if (retSerial != serial && !retTan.empty()) { // a routine returned a real with derivatives
      r.has = true;
      r.tan = retTan;
    }
  }
  return &cache.insert(std::make_pair(e, r)).first->second;
}

OpqCache pendingOp; // results of calls evaluated by a declaration, handed to the update of its derivative variables
double adSlot = 0.; // value handed from a pre-evaluated call to the assignment

double opaqueSeed(const OpaqueRes &r, int k) {
  if (k < 0 || (size_t)k >= r.tan.size() || r.tan[k].empty()) return 0.;
  const long i = params[k].isArray ? ff_ad_curDir : 0;
  return (i >= 0 && i < (long)r.tan[k].size()) ? r.tan[k][i] : 0.;
}


typedef adouble (*Rule1)(const adouble &);
struct Fn1Entry {
  const void *f;
  Rule1 rule;
};
adouble r_sin(const adouble &x) { return sin(x); }
adouble r_cos(const adouble &x) { return cos(x); }
adouble r_tan(const adouble &x) { return tan(x); }
adouble r_asin(const adouble &x) { return asin(x); }
adouble r_acos(const adouble &x) { return acos(x); }
adouble r_atan(const adouble &x) { return atan(x); }
adouble r_sinh(const adouble &x) { return sinh(x); }
adouble r_cosh(const adouble &x) { return cosh(x); }
adouble r_tanh(const adouble &x) { return tanh(x); }
adouble r_exp(const adouble &x) { return exp(x); }
adouble r_log(const adouble &x) { return log(x); }
adouble r_log10(const adouble &x) { return log10(x); }
adouble r_sqrt(const adouble &x) { return sqrt(x); }
adouble r_abs(const adouble &x) { return abs(x); }
adouble r_cbrt(const adouble &x) { // not pow(x,1./3.): that is undefined for x < 0
  const double v = x.value(), r = std::cbrt(v);
  if (v == 0.) return adouble(0.);
  return r + (x - v) * (1. / (3. * r * r));
}
adouble r_zero(const adouble &x) { return adouble(x.value() * 0.); } // piecewise constant: floor, ceil, rint

#define FN1(F) { (const void *)static_cast<double (*)(double)>(::F), r_##F }
const Fn1Entry fn1Table[] = {
  FN1(sin), FN1(cos), FN1(tan), FN1(asin), FN1(acos), FN1(atan), FN1(sinh), FN1(cosh), FN1(tanh),
  FN1(exp), FN1(log), FN1(log10), FN1(sqrt), FN1(cbrt),
  { (const void *)static_cast<double (*)(double)>(::floor), r_zero },
  { (const void *)static_cast<double (*)(double)>(::ceil), r_zero },
  { (const void *)static_cast<double (*)(double)>(::rint), r_zero },
};
#undef FN1

adouble ev(Expression e, int ty, Ctx &c) {
  AdDesc d;
  if (e->AdDescribe(d)) {
    switch (d.kind) {
      case AdDesc::CONST: return adouble(d.value);
      case AdDesc::ADD: return ev(d.a, d.ta, c) + ev(d.b, d.tb, c);
      case AdDesc::SUB: return ev(d.a, d.ta, c) - ev(d.b, d.tb, c);
      case AdDesc::MUL: return ev(d.a, d.ta, c) * ev(d.b, d.tb, c);
      case AdDesc::DIV: return ev(d.a, d.ta, c) / ev(d.b, d.tb, c);
      case AdDesc::POW: {
        const size_t n0 = c.seeds.size();
        adouble x = ev(d.a, d.ta, c);
        const size_t n1 = c.seeds.size();
        adouble y = ev(d.b, d.tb, c);
        const bool xvar = n1 != n0, yvar = c.seeds.size() != n1; // does the operand depend on any variable?
        const double xv = x.value(), yv = y.value();
        // The general rule needs log(x): use it only if the exponent really varies and log(x) exists.
        // Otherwise (x^2 with x <= 0, ...) the exponent is a constant: d(x^y) = y x^(y-1) dx.
        if (yvar && xv > 0.) return pow(x, y);
        if (!xvar || yv == 0.) return adouble(std::pow(xv, yv));
        return pow(x, yv);
      }
      case AdDesc::NEG: return -ev(d.a, d.ta, c);
      case AdDesc::FUNC1: {
        for (size_t i = 0; i < sizeof(fn1Table) / sizeof(fn1Table[0]); i++)
          if (fn1Table[i].f == d.fn) {
            const size_t n0 = c.seeds.size();
            adouble x = ev(d.a, d.ta ? d.ta : 1, c);
            adouble r = fn1Table[i].rule(x);
            // an argument without variables: a constant, even where the derivative is infinite (sqrt(0))
            if (c.seeds.size() == n0) return adouble(r.value());
            return r;
          }
        std::map<const void *, int>::const_iterator it = extraFn1.find(d.fn);
        if (it != extraFn1.end() && it->second == FF_AD_ABS) return r_abs(ev(d.a, d.ta ? d.ta : 1, c));
        warnOnce("a math function (" + nodeName(e) + ")");
        break;
      }
      case AdDesc::FUNC1S: { // E_F0_Func1: reading a real variable, or a cast
        double val, seed;
        if (readVariable(c, d.a, val, seed)) {
          LeafSrc ls;
          ls.kind = (c.srcs && noDeriv.count(d.a)) ? 0 : 1;
          ls.lv = d.a;
          return *newLeaf(c, val, seed, &ls);
        }
        // a finite element function that carries derivatives (w, dx(w), ...)
        ff_ad_feSeedPossible = false;
        if (ff_ad_fe_leaf(c.s, d.fn, d.a, c.k, seed)) {
          c.posDep = true;
          if (ff_ad_feSeedPossible || c.srcs) c.seedPossible = true;
          LeafSrc ls;
          ls.kind = 2;
          ls.fn = d.fn;
          ls.a = d.a;
          return *newLeaf(c, valueOf(c.s, e, 1), seed, &ls);
        }
        // a cast of a long expression, or something we do not know: a constant
        break;
      }
      case AdDesc::FEPOINT: { // F(X, Y): F(x0,y0) + F_x dX + F_y dY + (dF/dp)(x0,y0)
        adouble X = ev(d.b, 1, c), Y = ev(d.c, 1, c);
        const double x0 = X.value(), y0 = Y.value();
        double val = 0., fx = 0., sd = 0., fy = 0.;
        c.posDep = true;
        ff_ad_feSeedPossible = false;
        if (!ff_ad_fe_point(c.s, d.a, x0, y0, c.srcs ? -1 : c.k, true, fx, fy, sd, &val)) {
          warnOnce("the value of a finite element function without derivatives at a point");
          return adouble(valueOf(c.s, e, 1));
        }
        if (ff_ad_feSeedPossible || c.srcs) c.seedPossible = true;
        adouble R = adouble(val) + fx * (X - x0) + fy * (Y - y0);
        if (c.srcs) {
          LeafSrc ls;
          ls.kind = noDeriv.count(d.a) ? 0 : 4;
          ls.a = d.a;
          ls.px = x0;
          ls.py = y0;
          R = R + *newLeaf(c, 0., 0., &ls);
        }
        else if (sd != 0.) R = R + *newLeaf(c, 0., sd);
        return R;
      }
      default: warnOnce("an operation (" + nodeName(e) + ")"); break;
    }
    if (d.kind == AdDesc::FUNC1S) { // cast: constant
      c.posDep = true;
      if (ty) return adouble(valueOf(c.s, e, ty));
    }
  }
  else {
    double val, seed;
    if (readVariable(c, e, val, seed)) { // a bare variable
      LeafSrc ls;
      ls.kind = (c.srcs && noDeriv.count(e)) ? 0 : 1;
      ls.lv = e;
      return *newLeaf(c, val, seed, &ls);
    }
    c.posDep = true;
    if (c.opq && ty == 1 && isCallLike(e)) { // a call of a routine returning a real, an integral, ...
      const OpaqueRes *r = opaqueGet(c.s, *c.opq, e);
      if (r->has) {
        c.seedPossible = true;
        LeafSrc ls;
        ls.kind = 3;
        ls.ores = r;
        return *newLeaf(c, r->value, c.srcs ? 0. : opaqueSeed(*r, c.k), &ls);
      }
      warnNode(e);
      return adouble(r->value);
    }
    if (traceAD) std::cerr << "ffad: opaque node " << nodeName(e) << std::endl;
    if (!ty) {
      warnNode(e);
      return adouble(0.);
    }
    if (ty != 2) warnNode(e); // a long expression carries no derivative
  }
  c.posDep = true;
  return adouble(ty ? valueOf(c.s, e, ty) : 0.);
}

// Evaluates, before the tape is started, the opaque real nodes of an expression (calls of routines, integrals):
// their own tangent computations record on the same tape and must not be nested in this one.
bool hasCall(Expression e, int ty) { // does the expression contain a routine call or an integral? (static)
  if (ty != 1) return false;
  std::unordered_map<const E_F0 *, char>::const_iterator it = hasCallCls.find(e);
  if (it != hasCallCls.end()) return it->second != 0;
  bool r = false;
  AdDesc d;
  if (e->AdDescribe(d)) {
    switch (d.kind) {
      case AdDesc::ADD:
      case AdDesc::SUB:
      case AdDesc::MUL:
      case AdDesc::DIV:
      case AdDesc::POW: r = hasCall(d.a, d.ta) || hasCall(d.b, d.tb); break;
      case AdDesc::NEG: r = hasCall(d.a, d.ta); break;
      case AdDesc::FUNC1: r = hasCall(d.a, d.ta ? d.ta : 1); break;
      case AdDesc::FEPOINT: r = hasCall(d.b, 1) || hasCall(d.c, 1); break;
      default: break;
    }
  }
  else r = isCallLike(e);
  hasCallCls[e] = r;
  return r;
}

void prepass(Ctx &c, Expression e, int ty) {
  if (!c.opq || ty != 1 || !hasCall(e, ty)) return;
  AdDesc d;
  if (e->AdDescribe(d)) {
    switch (d.kind) {
      case AdDesc::ADD:
      case AdDesc::SUB:
      case AdDesc::MUL:
      case AdDesc::DIV:
      case AdDesc::POW:
        prepass(c, d.a, d.ta);
        prepass(c, d.b, d.tb);
        break;
      case AdDesc::NEG: prepass(c, d.a, d.ta); break;
      case AdDesc::FEPOINT:
        prepass(c, d.b, 1);
        prepass(c, d.c, 1);
        break;
      case AdDesc::FUNC1: prepass(c, d.a, d.ta ? d.ta : 1); break;
      default: break;
    }
    return;
  }
  if (isCallLike(e)) opaqueGet(c.s, *c.opq, e);
}

// derivative with respect to parameter k of `lhs op= rhs` (op "=" : just rhs),
// using the values and shadows currently in the stack
struct TanInfo {
  bool posDep, seedPossible, anySeed;
  TanInfo() : posDep(false), seedPossible(false), anySeed(false) {}
};

double tangent(Stack s, Expression lhs, Expression rhs, int rtype, char op, int k, TanInfo *info = nullptr, OpqCache *shared = nullptr) {
  Ctx c(s, k);
  OpqCache opq;
  c.opq = shared ? shared : &opq; // a shared cache: the routine calls of a statement run once for all parameters
  if (rtype) prepass(c, rhs, rtype);
  adept::Stack &T = tape();
  T.new_recording();
  adouble R = rtype ? ev(rhs, rtype, c) : adouble(0.);
  adouble res;
  if (op == '=') res = R;
  else {
    double xv, xs;
    if (!readVariable(c, lhs, xv, xs)) return 0.;
    adouble X = *newLeaf(c, xv, xs);
    switch (op) {
      case '+': res = X + R; break;
      case '-': res = X - R; break;
      case '*': res = X * R; break;
      default: res = X / R; break;
    }
  }
  if (info) {
    info->posDep = c.posDep;
    info->seedPossible = c.seedPossible;
    info->anySeed = c.nonzero;
  }
  if (traceAD) std::cerr << "ffad: tangent k=" << k << " op=" << op << " rtype=" << rtype << " leaves=" << c.seeds.size() << " nonzero=" << c.nonzero << std::endl;
  if (!c.nonzero) return 0.;
  for (size_t i = 0; i < c.seeds.size(); i++)
    c.seeds[i].first->set_gradient(c.seeds[i].second);
  T.compute_tangent_linear();
  return res.get_gradient();
}

// ------------------------------------------------- derivatives along array parameters
// seeds[i] of a leaf for array parameter k, i < n
void leafSeeds(Stack s, const LeafSrc &L, int k, long n, std::vector<double> &out) {
  out.assign(n, 0.);
  if (L.kind == 1) {
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = shadows.find(L.lv);
    if (it == shadows.end() || (size_t)k >= it->second.size() || !it->second[k]) return;
    KN<double> *ar = GetAny<KN<double> *>((*it->second[k])(s));
    if (ar)
      for (long i = 0; i < n && i < (long)ar->N(); i++) out[i] = (*ar)[i];
  }
  else if (L.kind == 2) {
    const long save = ff_ad_curDir;
    for (long i = 0; i < n; i++) {
      ff_ad_curDir = i;
      double sd = 0.;
      if (ff_ad_fe_leaf(s, L.fn, L.a, k, sd)) out[i] = sd;
    }
    ff_ad_curDir = save;
  }
  else if (L.kind == 4) {
    const long save = ff_ad_curDir;
    for (long i = 0; i < n; i++) {
      ff_ad_curDir = i;
      double fx, fy, sd = 0.;
      if (ff_ad_fe_point(s, L.a, L.px, L.py, k, false, fx, fy, sd)) out[i] = sd;
    }
    ff_ad_curDir = save;
  }
  else if (L.kind == 3 && L.ores) {
    if ((size_t)k < L.ores->tan.size())
      for (long i = 0; i < n && i < (long)L.ores->tan[k].size(); i++) out[i] = L.ores->tan[k][i];
  }
}

// tape of `lhs op rhs` in collect mode (reverse sweep): the partial derivatives with respect to the leaves
void collectRun(Ctx &c, Expression lhs, Expression rhs, int rtype, char op, std::vector<double> &partial) {
  if (rtype) prepass(c, rhs, rtype);
  adept::Stack &T = tape();
  T.new_recording();
  adouble R = rtype ? ev(rhs, rtype, c) : adouble(0.);
  adouble res;
  if (op == '=') res = R;
  else {
    double xv, xs;
    if (!lhs || !readVariable(c, lhs, xv, xs)) {
      partial.assign(c.seeds.size(), 0.);
      return;
    }
    LeafSrc ls;
    ls.kind = 1;
    ls.lv = lhs;
    adouble X = *newLeaf(c, xv, 0., &ls);
    switch (op) {
      case '+': res = X + R; break;
      case '-': res = X - R; break;
      case '*': res = X * R; break;
      default: res = X / R; break;
    }
  }
  partial.assign(c.seeds.size(), 0.);
  if (c.seeds.empty()) return;
  res.set_gradient(1.0);
  T.compute_adjoint();
  for (size_t j = 0; j < c.seeds.size(); j++) partial[j] = c.seeds[j].first->get_gradient();
}

long arrayParamSize(Stack s, int k) {
  KN<double> *pa = GetAny<KN<double> *>((*params[k].var)(s));
  return pa ? (long)pa->N() : 0L;
}

// the n derivatives of `lhs op rhs` with respect to the elements of the array parameter k
void tangentArray(Stack s, Expression lhs, Expression rhs, int rtype, char op, int k, std::vector<double> &out, OpqCache *shared = nullptr) {
  const long n = arrayParamSize(s, k);
  out.assign(n, 0.);
  Ctx c(s, -1);
  std::vector<LeafSrc> src;
  OpqCache opq;
  c.srcs = &src;
  c.opq = &opq;
  std::vector<double> partial, buf;
  collectRun(c, lhs, rhs, rtype, op, partial);
  for (size_t j = 0; j < partial.size(); j++) {
    if (partial[j] == 0. || src[j].kind == 0) continue;
    leafSeeds(s, src[j], k, n, buf);
    for (long i = 0; i < n; i++) out[i] += partial[j] * buf[i];
  }
}

int typeCode(aType t) {
  if (t == atype<double>()) return 1;
  if (t == atype<long>() || t == atype<bool>()) return 2;
  return 0;
}

} // namespace

struct AdPointGrad::Impl {
  std::vector<double> partial;
  std::vector<LeafSrc> src;
  std::vector<double> buf;
};
AdPointGrad::AdPointGrad() : p(new Impl) {}
AdPointGrad::~AdPointGrad() { delete p; }
void AdPointGrad::run(Stack s, Expression f) {
  Ctx c(s, -1);
  p->src.clear();
  c.srcs = &p->src;
  collectRun(c, nullptr, f, 1, '=', p->partial);
}
void AdPointGrad::accumulate(Stack s, int k, long n, double w, double *out) {
  for (size_t j = 0; j < p->partial.size(); j++) {
    if (p->partial[j] == 0. || p->src[j].kind == 0) continue;
    leafSeeds(s, p->src[j], k, n, p->buf);
    const double pw = w * p->partial[j];
    for (long i = 0; i < n; i++) out[i] += pw * p->buf[i];
  }
}

namespace {
// -------------------------------------------------------- expression nodes
// value: d(rhs)/d(param k), used to initialise the shadow of a new variable
class E_AdTangent : public E_F0 {
  Expression lhs, rhs;
  int rtype;
  char op;
  int k;
public:
  bool cacheable;     // used in coefficients: the value may be reused within an epoch (see ff_ad_epoch)
  mutable long cEpoch;
  mutable double cVal;
  E_AdTangent(Expression l, Expression r, int rt, char o, int kk, bool cache = false)
    : lhs(l), rhs(r), rtype(rt), op(o), k(kk), cacheable(cache), cEpoch(-1), cVal(0.), pValid(false), pVal(0.), pT(nullptr), pDir(0), pEpoch(-1) {}
  // the value at the last quadrature point (the same point is asked again for each test function / dof)
  mutable bool pValid;
  mutable double pKey[6], pVal;
  mutable const void *pT;
  mutable long pDir, pEpoch;
  AnyType operator()(Stack s) const {
    if (cacheable && cEpoch == ff_ad_epoch) return SetAny<double>(cVal);
    double key[6] = {0, 0, 0, 0, 0, 0};
    const void *kT = nullptr;
    if (cacheable) {
      ff_ad_point_key(s, key, kT);
      if (pValid && pEpoch == ff_ad_epoch && pDir == ff_ad_curDir && pT == kT && memcmp(pKey, key, sizeof(key)) == 0)
        return SetAny<double>(pVal);
    }
    TanInfo info;
    const double v = tangent(s, lhs, rhs, rtype, op, k, &info);
    if (traceAD && getenv("FF_AD_TRACE2")) std::cerr << "WALK " << (const void *)this << " k=" << k << " P=" << key[0] << "," << key[1] << " T=" << kT << " ep=" << ff_ad_epoch << " valid=" << pValid << " pep=" << pEpoch << std::endl;
    if (cacheable) {
      memcpy(pKey, key, sizeof(key));
      pT = kT;
      pDir = ff_ad_curDir;
      pEpoch = ff_ad_epoch;
      pVal = v;
      pValid = true;
    }
    // a value that did not read anything position dependent is constant; a zero without any possible
    // nonzero derivative function is zero everywhere
    if (cacheable && (!info.posDep || (v == 0. && !info.seedPossible && !info.anySeed))) {
      cEpoch = ff_ad_epoch;
      cVal = v;
    }
    return SetAny<double>(v);
  }
  operator aType() const { return atype<double>(); }
  bool MeshIndependent() const { return rhs ? rhs->MeshIndependent() : true; }
};

// the assignment itself, plus the update of the shadows (old values are read first)
class E_AdAssign : public E_F0 {
  Expression orig, lhs, rhs;
  aType origType;
  int rtype;
  char op;
  std::vector<Expression> sh;
  int self; // index of the parameter being assigned, or -1
  Expression callNode; // the right-hand side is a call evaluated here once (orig then reads adSlot), or null
public:
  E_AdAssign(Expression o, aType ot, Expression l, Expression r, int rt, char opc, const std::vector<Expression> &s, int sf, Expression call = nullptr)
    : orig(o), lhs(l), rhs(r), origType(ot), rtype(rt), op(opc), sh(s), self(sf), callNode(call) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    std::vector<double> t(sh.size());
    std::vector<std::vector<double> > ta(sh.size());
    OpqCache opq; // routine calls / integrals of the right-hand side: evaluated once for all parameters
    if (!orig) opq.swap(pendingOp); // a declaration: the call was evaluated by E_AdCallFirst
    else if (callNode) opaqueGet(s, opq, callNode);
    const bool off = !noDeriv.empty() && noDeriv.count(lhs); // noderiv(lhs): nothing to compute
    for (size_t k = 0; k < sh.size(); k++) {
      if (off || !sh[k]) continue;
      if (params[k].isArray) tangentArray(s, lhs, rhs, rtype, op, (int)k, ta[k], &opq);
      else t[k] = tangent(s, lhs, rhs, rtype, op, (int)k, nullptr, &opq);
    }
    // a parameter stays the independent variable when it is given a new value
    // (parameter sweeps): d p_i / d p_i = 1 whatever is assigned
    if (self >= 0) t[self] = 1.;
    if (callNode) adSlot = opq[callNode].value;
    AnyType r = orig ? (*orig)(s) : SetAny<long>(0L);
    for (size_t k = 0; k < sh.size(); k++) {
      if (off || !sh[k]) continue;
      if (params[k].isArray) {
        KN<double> *ar = GetAny<KN<double> *>((*sh[k])(s));
        for (long i = 0; i < (long)ar->N() && i < (long)ta[k].size(); i++) (*ar)[i] = ta[k][i];
      }
      else *GetAny<double *>((*sh[k])(s)) = t[k];
    }
    ff_ad_epoch++;
    return r;
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return origType; }
};

class E_AdSeq : public E_F0 {
  Expression e;
public:
  E_AdSeq(Expression ee) : e(ee) {}
  AnyType operator()(Stack s) const {
    if (e) (*e)(s);
    return SetAny<long>(0L);
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return atype<long>(); }
};

// the initial value of a real that is a routine call / integral: evaluated once, its derivatives kept for the
// update of the derivative variables (E_AdAssign without assignment)
class E_AdCallFirst : public E_F0 {
  Expression call;
public:
  E_AdCallFirst(Expression c) : call(c) {}
  AnyType operator()(Stack s) const {
    pendingOp.clear();
    return SetAny<double>(opaqueGet(s, pendingOp, call)->value);
  }
  operator aType() const { return atype<double>(); }
};
// the value computed by E_AdAssign for the assignment that follows
class E_AdSlot : public E_F0 {
public:
  AnyType operator()(Stack) const { return SetAny<double>(adSlot); }
  operator aType() const { return atype<double>(); }
};

// size of the array parameter k
class E_AdParamSize : public E_F0 {
  int k;
public:
  E_AdParamSize(int kk) : k(kk) {}
  AnyType operator()(Stack s) const { return SetAny<long>(arrayParamSize(s, k)); }
  operator aType() const { return atype<long>(); }
};

// fills the array shadow `arr` (derivatives of `rhs` along the array parameter k); zeros without rhs
class E_AdArrayFill : public E_F0 {
  Expression arr, rhs;
  int rtype, k;
public:
  E_AdArrayFill(Expression a, Expression r, int rt, int kk) : arr(a), rhs(r), rtype(rt), k(kk) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    KN<double> *ar = GetAny<KN<double> *>((*arr)(s));
    std::vector<double> t;
    if (rhs && rtype) tangentArray(s, nullptr, rhs, rtype, '=', k, t);
    for (long i = 0; i < (long)ar->N(); i++) (*ar)[i] = i < (long)t.size() ? t[i] : 0.;
    return SetAny<long>(0L);
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return atype<long>(); }
};

// noderiv(...) at run time: releases the derivative arrays already allocated for the listed reals
class E_AdFree : public E_F0 {
  std::vector<Expression> arrays;
public:
  E_AdFree(const std::vector<Expression> &a) : arrays(a) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    for (size_t i = 0; i < arrays.size(); i++) {
      KN<double> *ar = GetAny<KN<double> *>((*arrays[i])(s));
      if (ar && ar->N()) ar->resize(0);
    }
    return SetAny<long>(0L);
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return atype<long>(); }
};

// `return expr;` of a routine returning a real: record the derivatives of expr, then return
class E_AdReturn : public E_F0 {
  Expression thr, expr;
  int rtype;
public:
  E_AdReturn(Expression t, Expression e, int rt) : thr(t), expr(e), rtype(rt) {}
  AnyType operator()(Stack s) const {
    std::vector<std::vector<double> > rt(params.size());
    OpqCache opq;
    for (size_t k = 0; k < params.size(); k++) {
      if (params[k].isArray) tangentArray(s, nullptr, expr, rtype, '=', (int)k, rt[k], &opq);
      else rt[k].assign(1, tangent(s, nullptr, expr, rtype, '=', (int)k, nullptr, &opq));
    }
    retTan.swap(rt);
    retSerial++;
    return (*thr)(s);
  }
  operator aType() const { return atype<void>(); }
};

// ----------------------------------------------------------- compile time
// d(X)/d(p) is written X_p in scripts. The lexer cannot read such an identifier
// (the underscore is an operator), so the shadow is stored under that name but
// reached through the operator `_` defined below: X_p is `X _ p`.
std::string shadowName(const std::string &x, const std::string &p) { return x + "_" + p; }

// declares real `sname` initialised by `init`, returns the declaration code
C_F0 declareShadow(const std::string &sname, const C_F0 &init, Expression &var) {
  if (FindType(sname.c_str()))
    CompileError(" paramderiv: the derivative variable " + sname + " would hide an existing identifier; rename one of them ");
  const char *key = strdup(sname.c_str()); // identifiers keep the pointer
  C_F0 d = currentblock->NewVar<LocalVariable>(key, atype<double *>(), init);
  var = Find(key).LeftValue();
  return d;
}

// declares the real[int] shadow of a real for the array parameter k; returns the declaration code
C_F0 declareShadowArray(const std::string &sname, int k, Expression &var) {
  if (FindType(sname.c_str()))
    CompileError(" paramderiv: the derivative variable " + sname + " would hide an existing identifier; rename one of them ");
  const char *key = strdup(sname.c_str());
  C_F0 size(new E_AdParamSize(k), atype<long>());
  C_F0 d = currentblock->NewVar<LocalVariable>(key, atype<KN<double> *>(), size);
  var = Find(key).LeftValue();
  return d;
}

C_F0 constant(double v) { return C_F0(new EConstant<double>(v), atype<double>()); }

class OneOperatorParamDeriv : public OneOperator {
public:
  OneOperatorParamDeriv() : OneOperator(map_type[typeid(long).name()], true) {}
  E_F0 *code(const basicAC_F0 &args) const {
    if (!params.empty()) CompileError(" paramderiv(...) can be used only once per script ");
    const int n = args.size();
    if (n == 0) CompileError(" paramderiv(p1, p2, ...) needs at least one real variable ");
    // name of a variable, found from its expression in the live scopes
    std::map<const E_F0 *, std::string> names;
    for (ListOfTOfId::const_iterator t = tables_of_identifier.begin(); t != tables_of_identifier.end(); ++t)
      for (TableOfIdentifier::const_iterator i = (*t)->m.begin(); i != (*t)->m.end(); ++i)
        if (i->second.first == atype<double *>()) names[i->second.second] = i->first;
    for (int i = 0; i < n; i++) {
      const E_F0 *v = args[i].LeftValue();
      const E_F0 *fbase = ff_ad_dof_base(v); // w[] for a finite element function w
      const LocalVariable *lv = dynamic_cast<const LocalVariable *>(v);
      const bool isArr = fbase || (lv && lv->t == atype<KN<double> *>());
      if (noDeriv.count(v) || (fbase && noDeriv.count(fbase)))
        CompileError(" paramderiv: a parameter cannot be listed in noderiv(...) ");
      if (!isArr && (!lv || lv->t != atype<double *>() || !names.count(v)))
        CompileError(" paramderiv: arguments must be plain real variables, real[int] arrays or w[] (the dofs of a finite element function) ");
      Param p;
      p.var = v;
      p.base = fbase;
      p.isArray = isArr;
      if (fbase) {
        for (ListOfTOfId::const_iterator t2 = tables_of_identifier.begin(); t2 != tables_of_identifier.end() && p.name.empty(); ++t2)
          for (TableOfIdentifier::const_iterator i2 = (*t2)->m.begin(); i2 != (*t2)->m.end(); ++i2)
            if (i2->second.second == fbase) { p.name = i2->first; break; }
        if (p.name.empty()) CompileError(" paramderiv: cannot find the name of the function in w[] ");
      }
      else if (isArr) {
        for (ListOfTOfId::const_iterator t2 = tables_of_identifier.begin(); t2 != tables_of_identifier.end() && p.name.empty(); ++t2)
          for (TableOfIdentifier::const_iterator i2 = (*t2)->m.begin(); i2 != (*t2)->m.end(); ++i2)
            if (i2->second.second == v) { p.name = i2->first; break; }
        if (p.name.empty()) CompileError(" paramderiv: cannot find the name of an array argument ");
      }
      else p.name = names[v];
      params.push_back(p);
    }
    std::vector<std::string> pn;
    for (size_t j = 0; j < params.size(); j++) pn.push_back(params[j].name);

    C_F0 seq;
    bool first = true;
    auto append = [&](const C_F0 &c) {
      if (first) { seq = c; first = false; }
      else seq = C_F0(seq, c);
    };
    // derivatives of the parameters with respect to each other (reals only: a
    // finite element function parameter has its derivative arrays, see ffad_fem.cpp)
    for (size_t i = 0; i < params.size(); i++) {
      if (params[i].isArray) continue;
      std::vector<Expression> sh(params.size());
      for (size_t j = 0; j < params.size(); j++) {
        if (!params[j].isArray)
          append(declareShadow(shadowName(params[i].name, params[j].name), constant(i == j ? 1. : 0.), sh[j]));
        else { // a real does not depend on the elements of an array parameter
          append(declareShadowArray(shadowName(params[i].name, params[j].name), (int)j, sh[j]));
          append(C_F0(new E_AdArrayFill(sh[j], nullptr, 0, (int)j), atype<long>()));
        }
      }
      shadows[params[i].var] = sh;
    }
    // the other reals of the current scope: derivative 0 until they are assigned
    std::vector<std::pair<std::string, const E_F0 *> > others;
    std::vector<std::string> outer;
    for (ListOfTOfId::const_iterator t = tables_of_identifier.begin(); t != tables_of_identifier.end(); ++t) {
      const bool current = (t == tables_of_identifier.begin());
      for (TableOfIdentifier::const_iterator i = (*t)->m.begin(); i != (*t)->m.end(); ++i) {
        if (i->second.first != atype<double *>() || !dynamic_cast<const LocalVariable *>(i->second.second)) continue;
        if (shadows.count(i->second.second)) continue;
        if (noDeriv.count(i->second.second)) { // no derivative variables (its assignments are still followed)
          shadows[i->second.second] = std::vector<Expression>(params.size(), nullptr);
          continue;
        }
        if (current) others.push_back(std::make_pair(std::string(i->first), i->second.second));
        else outer.push_back(i->first);
      }
    }
    for (size_t o = 0; o < others.size(); o++) {
      std::vector<Expression> sh(params.size());
      for (size_t j = 0; j < params.size(); j++) {
        if (!params[j].isArray) append(declareShadow(shadowName(others[o].first, params[j].name), constant(0.), sh[j]));
        else {
          append(declareShadowArray(shadowName(others[o].first, params[j].name), (int)j, sh[j]));
          append(C_F0(new E_AdArrayFill(sh[j], nullptr, 0, (int)j), atype<long>()));
        }
      }
      shadows[others[o].second] = sh;
    }
    { // finite element functions of the current scope declared before paramderiv
      bool anyFe = false;
      C_F0 fe = ff_ad_fe_existing(anyFe);
      if (anyFe) append(fe);
    }
    if (!outer.empty()) {
      std::cerr << " paramderiv warning: reals of an enclosing scope declared before paramderiv are not differentiated:";
      for (size_t o = 0; o < outer.size(); o++) std::cerr << ' ' << outer[o];
      std::cerr << std::endl;
    }
    return new E_AdSeq(first ? nullptr : seq.LeftValue());
  }
};

// noderiv(u, v, ...): reals, finite element functions (u or u[]); other variables have no derivative anyway
class OneOperatorNoDeriv : public OneOperator {
public:
  OneOperatorNoDeriv() : OneOperator(map_type[typeid(long).name()], true) {}
  E_F0 *code(const basicAC_F0 &args) const {
    const int n = args.size();
    if (n == 0) CompileError(" noderiv(u, v, ...) needs at least one variable ");
    std::vector<Expression> arrays; // derivative arrays of reals, to be released
    for (int i = 0; i < n; i++) {
      const E_F0 *v = args[i].LeftValue();
      const E_F0 *fbase = ff_ad_dof_base(v); // u[]
      if (fbase) v = fbase;
      for (size_t j = 0; j < params.size(); j++)
        if (params[j].var == v || params[j].base == v)
          CompileError(" noderiv: " + params[j].name + " is a parameter of paramderiv(...) ");
      const LocalVariable *lv = dynamic_cast<const LocalVariable *>(v);
      const bool isFe = ff_ad_fe_noderiv(v);
      if (!isFe && !lv && !ff_ad_is_fe_type(args[i].left()))
        CompileError(" noderiv: the arguments must be variable names ");
      noDeriv.insert(v);
      std::map<const E_F0 *, std::vector<Expression> >::iterator it = shadows.find(v);
      if (it != shadows.end())
        for (size_t k = 0; k < it->second.size(); k++) {
          if (it->second[k] && params[k].isArray) arrays.push_back(it->second[k]);
          it->second[k] = nullptr; // in place: the walker keeps a pointer to this vector
        }
    }
    return new E_AdFree(arrays);
  }
};

// X_p for a real X and a parameter p: the shadow variable itself (an lvalue)
class OneOperatorDerivReal : public OneOperator {
public:
  OneOperatorDerivReal() : OneOperator(atype<double *>(), atype<double *>(), atype<double *>()) {}
  E_F0 *code(const basicAC_F0 &args) const {
    Expression x = args[0].LeftValue(), p = args[1].LeftValue();
    int k = -1;
    for (size_t i = 0; i < params.size(); i++)
      if (params[i].var == p) k = (int)i;
    if (k < 0) CompileError(" X_p: p must be one of the parameters of paramderiv(...) ");
    if (params[k].isArray) CompileError(" X_p: the derivative of a real with respect to a finite element function (all its dofs) is not available ");
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = shadows.find(x);
    if (it == shadows.end() || !it->second[k]) CompileError(" X_p: this real has no derivative variable (listed in noderiv, or declared in an outer scope before paramderiv?) ");
    return it->second[k];
  }
};

} // namespace

bool ff_ad_noderiv(const E_F0 *var) { return !noDeriv.empty() && noDeriv.count(var) != 0; }

Expression ff_ad_real_shadow(const E_F0 *x, int k) {
  std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = shadows.find(x);
  if (it == shadows.end() || k < 0 || (size_t)k >= it->second.size()) return nullptr;
  return it->second[k];
}

C_F0 ff_ad_return(const C_F0 &thr, aType rtype, const C_F0 &expr) {
  if (params.empty() || rtype != atype<double>()) return thr;
  C_F0 re = rtype->CastTo(expr).RightExp();
  const int rt = typeCode(re.left());
  if (!rt) return thr;
  return C_F0(new E_AdReturn(thr.LeftValue(), re.LeftValue(), rt), atype<void>());
}

bool ff_ad_param_is_array(int k) { return k >= 0 && (size_t)k < params.size() && params[k].isArray; }
const E_F0 *ff_ad_param_var(int k) { return params[k].var; }
const E_F0 *ff_ad_param_base(int k) { return params[k].base; }

int ff_ad_param_index(Expression p) {
  for (size_t i = 0; i < params.size(); i++)
    if (params[i].var == p || (params[i].base && params[i].base == p)) return (int)i;
  return -1;
}

// ------------------------------------------------------------- public API
bool ff_ad_on() { return !params.empty(); }
int ff_ad_nparams() { return (int)params.size(); }
std::string ff_ad_param_name(int k) { return params[k].name; }
std::string ff_ad_shadow_name(const std::string &x, const std::string &p) { return shadowName(x, p); }
int ff_ad_type_code(aType t) { return typeCode(t); }
C_F0 ff_ad_tangent_expr(Expression expr, int rtype, int k) {
  return C_F0(new E_AdTangent(nullptr, expr, rtype, '=', k, true), atype<double>());
}
void ff_ad_addFn1(const void *f, int code) { extraFn1[f] = code; }

void ff_ad_register() {
  tape();
  pool(); // before any new_recording()
  Global.Add("paramderiv", "(", new OneOperatorParamDeriv());
  Global.Add("noderiv", "(", new OneOperatorNoDeriv());
  TheOperators->Add("_", new OneOperatorDerivReal());
}

C_F0 ff_ad_decl(const C_F0 &decl, const char *name, aType dcltype, const C_F0 *init) {
  if (params.empty() || dcltype != atype<double *>()) return decl;
  Expression var = Find(name).LeftValue();
  if (!dynamic_cast<const LocalVariable *>(var)) return decl;
  C_F0 rexp;
  int rt = 0;
  if (init) {
    rexp = init->RightExp();
    rt = typeCode(rexp.left());
  }
  C_F0 res = decl;
  std::vector<Expression> sh(params.size());
  for (size_t k = 0; k < params.size(); k++) {
    if (params[k].isArray) {
      res = C_F0(res, declareShadowArray(shadowName(name, params[k].name), (int)k, sh[k]));
      res = C_F0(res, C_F0(new E_AdArrayFill(sh[k], nullptr, 0, (int)k), atype<long>())); // zeros; set below
      continue;
    }
    res = C_F0(res, declareShadow(shadowName(name, params[k].name), constant(0.), sh[k]));
  }
  shadows[var] = sh;
  if (rt) // one node sets all the derivative variables (the routine calls of the initial value run once for all)
    res = C_F0(res, C_F0(new E_AdAssign(nullptr, atype<long>(), var, rexp.LeftValue(), rt, '=', sh, -1), atype<long>()));
  return res;
}

C_F0 ff_ad_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op) {
  if (params.empty()) return assign;
  { // X[] = ... for a finite element function X
    C_F0 handled;
    if (ff_ad_dof_assign(assign, lhs, rhs, op, handled)) return handled;
    if (ff_ad_fe_assign(assign, lhs, rhs, op, handled)) return handled;
  }
  Expression var = lhs.LeftValue();
  std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = shadows.find(var);
  if (it == shadows.end()) return assign;
  if (ff_ad_noderiv(var)) // only tell the caches that a value has changed
    return C_F0(new E_AdAssign(assign.LeftValue(), assign.left(), var, nullptr, 0, op[0],
                               std::vector<Expression>(params.size(), nullptr), -1),
                assign.left());
  C_F0 rexp = rhs.RightExp();
  const int rt = typeCode(rexp.left());
  int self = -1;
  for (size_t i = 0; i < params.size(); i++)
    if (params[i].var == var) self = (int)i;
  if (rt == 1 && isCallLike(rexp.LeftValue())) { // x = J(...): the call runs once, its value feeds the assignment
    C_F0 slot(new E_AdSlot(), atype<double>());
    C_F0 a2(TheOperators, op, lhs, slot);
    return C_F0(new E_AdAssign(a2.LeftValue(), a2.left(), var, rexp.LeftValue(), rt, op[0], it->second, self, rexp.LeftValue()), a2.left());
  }
  return C_F0(new E_AdAssign(assign.LeftValue(), assign.left(), var, rexp.LeftValue(), rt, op[0], it->second, self), assign.left());
}

C_F0 ff_ad_init_expr(aType dcltype, const C_F0 &init) {
  if (params.empty() || dcltype != atype<double *>()) return init;
  C_F0 rexp = init.RightExp();
  if (typeCode(rexp.left()) != 1 || !isCallLike(rexp.LeftValue())) return init;
  return C_F0(new E_AdCallFirst(rexp.LeftValue()), atype<double>());
}
