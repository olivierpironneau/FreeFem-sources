// Automatic differentiation through `solve`: see ffad.hpp.
//
// For   solve A(u, v) = a(u,v) + l(v) + on(.., u = g);        (residual form R(u;v) = 0)
// and a parameter p, the derivative du/dp solves the tangent problem
//        a(du, v) + [ da/dp(u, v) + dl/dp(v) ] + on(.., du = dg/dp) = 0
// i.e. the same bilinear form, applied to the shadow variable u_p, plus
// linear terms obtained from the original ones by differentiating their
// coefficients with respect to p (ffad.cpp walks the coefficient expressions),
// the bilinear ones being applied to the known solution u.
// The tangent problems are built when the solve is compiled and run right
// after it, so u_b, u_c, ... always follow u.
//
// A parameter can also be an array, paramderiv(a) with `real[int] a(n)` (any n):
// it stands for its n elements, and u_a is an ARRAY of n finite element functions,
// u_a[i] = du/da[i]. The array enters the problem through the functions that are
// filled from it, for instance
//        w[] = a;                  // w = a at the nodes: w_a[i] is the i-th unit vector
//        solve A(u,v) = int2d(Th)(w*dx(u)*dx(v)) ...
// Every finite element function X owns its derivative functions (X_b for a real
// parameter, the array X_a for an array parameter); in a coefficient, X, dx(X),
// dy(X), ... contribute the same operator applied to them (ev() in ffad.cpp calls
// ff_ad_fe_leaf). For an array parameter the tangent problem is solved once per
// element i, with the "current direction" i selecting X_a[i], and the result is
// copied into u_a[i].
#include <config.h>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <vector>
#include <string>

#include "rgraph.hpp"
#include "error.hpp"
#include "AFunction.hpp"
#include "HashMatrix.hpp"
#include "SparseLinearSolver.hpp"
#include "Mesh3dn.hpp"
#include "MeshPoint.hpp"
#include "lgfem.hpp"
#include "lgmesh3.hpp"
#include "lgsolver.hpp"
#include "problem.hpp"
#include "ffad.hpp"

extern ListOfTOfId tables_of_identifier; // global.cpp

long ff_ad_curDir = 0; // element of the array parameter being solved or differentiated
long ff_ad_epoch = 0;
long ff_ad_primalEpoch = 0;
bool ff_ad_feSeedPossible = false;

namespace {

// the expression of identifier `name` in the live scopes, or null (Find() would stop the compilation)
const E_F0 *lookupIdentifier(const char *name) {
  for (ListOfTOfId::const_iterator i = tables_of_identifier.begin(); i != tables_of_identifier.end(); ++i) {
    C_F0 f = (*i)->Find(name);
    if (f.NotNull()) return f.LeftValue();
  }
  return nullptr;
}

// a finite element variable as it was declared: kept for every declaration so that
// paramderiv can still equip the ones declared before it
struct FeDecl {
  std::string name;
  const E_F0 *var;
  C_F0 space; // the finite element space (type) it was declared with
  bool cplx;
  int dim;
  Block *block;
};
std::vector<FeDecl> feDecls;

std::map<std::string, std::vector<std::string> > feShadows; // FE variable -> its derivative variables (arrays for array parameters)
std::map<std::string, std::vector<std::string> > feTans;    // FE variable -> the function the tangent solve writes into, per parameter
std::map<const E_F0 *, std::vector<Expression> > feShadowExpr; // FE variable expression -> its derivative variables (null: none)

// what a coefficient needs from a finite element function X: for every parameter k, the
// operator (op_id, op_dx, ...) applied to X's derivative function (X_b), or to the element of
// X_a selected by the current direction; `active` once something has filled X's derivatives
struct FeLeaf {
  std::vector<std::map<int, Expression> > seed;
  std::vector<bool> active;
  bool off = false;        // listed in noderiv(...): a constant, no derivative is ever stored
  std::vector<long> zEpoch; // per parameter: epoch of the zero test of the derivative function
  std::vector<char> zNonZero;
};
std::map<const E_F0 *, FeLeaf> feLeaf;
std::map<const E_F0 *, std::map<int, Expression> > feOwn; // FE variable -> dx(X), dy(X) (the function itself)
std::map<const void *, int> feOps; // function of the node "operator applied to a function" -> the operator
std::map<const E_F0 *, const E_F0 *> dofNode; // node built for X[] -> the expression of X
std::set<const E_F0 *> feOff;                 // finite element variables listed in noderiv(...)

// what a solve needs at run time to follow its tangent problems
struct TanSet {
  std::vector<const Problem *> probs;                 // one per parameter
  struct Out { Expression tan, arr; };                // the tangent solution, the array it goes into
  std::vector<std::vector<Out> > outs;                // per parameter (array parameters only)
  std::vector<const E_F0 *> unknowns;
  // all the unknowns listed in noderiv(...) (possibly after the solve was compiled)
  bool off() const {
    for (size_t i = 0; i < unknowns.size(); i++)
      if (!unknowns[i] || !ff_ad_noderiv(unknowns[i])) return false;
    return !unknowns.empty();
  }
};
std::map<const Problem *, TanSet> tangents; // primal solve -> tangent solves

const int feOpList[] = {Fem2D::op_id, Fem2D::op_dx, Fem2D::op_dy, Fem2D::op_dxx, Fem2D::op_dyy, Fem2D::op_dxy};

const char *opName(int op) {
  switch (op) {
    case Fem2D::op_dx: return "dx";
    case Fem2D::op_dy: return "dy";
    case Fem2D::op_dxx: return "dxx";
    case Fem2D::op_dyy: return "dyy";
    case Fem2D::op_dxy: return "dxy";
    case Fem2D::op_dz: return "dz";
    case Fem2D::op_dzz: return "dzz";
    case Fem2D::op_dxz: return "dxz";
    case Fem2D::op_dyz: return "dyz";
    default: return nullptr;
  }
}

// the operator `op` applied to the finite element function expression `u`
bool opOnKnownC(const C_F0 &u, int op, C_F0 &out) {
  if (op == Fem2D::op_id) {
    out = atype<double>()->CastTo(u);
    return true;
  }
  const char *nm = opName(op);
  if (!nm) return false;
  const Polymorphic *pop = Find(nm); // dx, dy, ...: the unary call dx(u)
  out = C_F0(pop, "(", u);
  return true;
}
bool opOnKnown(const std::string &uname, int op, C_F0 &out) { return opOnKnownC(Find(uname.c_str()), op, out); }

C_F0 diffCoef(const C_F0 &coef, int k) {
  C_F0 r = coef.RightExp();
  const int rt = ff_ad_type_code(r.left());
  if (!rt) return C_F0(new EConstant<double>(0.), atype<double>());
  return ff_ad_tangent_expr(r.LeftValue(), rt, k);
}

void warn(const std::string &s) { std::cerr << " paramderiv warning: " << s << std::endl; }

// the current direction (element of the array parameter being solved), a long
class E_AdCurDir : public E_F0 {
public:
  AnyType operator()(Stack) const { return SetAny<long>(ff_ad_curDir); }
  operator aType() const { return atype<long>(); }
};

// size of a real[int] variable, a long
class E_AdArrayN : public E_F0 {
  Expression f;
public:
  E_AdArrayN(Expression e) : f(e) {}
  AnyType operator()(Stack s) const {
    KN<double> *a = GetAny<KN<double> *>((*f)(s));
    return SetAny<long>(a ? (long)a->N() : 0L);
  }
  operator aType() const { return atype<long>(); }
};

// paramderiv(w[]): the dofs of w are the parameter, so w_w[i] is the i-th unit vector
class E_AdSeedUnit : public E_F0 {
  Expression var, shadow;
public:
  E_AdSeedUnit(Expression v, Expression sh) : var(v), shadow(sh) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    pfer xf = GetAny<pfer>((*var)(s));
    const long nd = (long)xf.first->newVh()->NbOfDF;
    pferarray arr = GetAny<pferarray>((*shadow)(s));
    for (long i = 0; i < arr.first->N; i++) {
      FEbase<double, v_fes> *dst = *(*arr.first)[(int)i];
      KN<double> t(nd);
      t = 0.;
      if (i < nd) t[i] = 1.;
      *dst = t;
    }
    return Nothing;
  }
  operator aType() const { return atype<void>(); }
};

} // namespace

const E_F0 *ff_ad_dof_base(const E_F0 *node) {
  std::map<const E_F0 *, const E_F0 *>::const_iterator it = dofNode.find(node);
  return it == dofNode.end() ? nullptr : it->second;
}

const std::vector<std::string> *ff_ad_fe_shadows(const std::string &name) {
  std::map<std::string, std::vector<std::string> >::const_iterator it = feShadows.find(name);
  return it == feShadows.end() ? nullptr : &it->second;
}

namespace {

void registerFeOps(const std::string &name, const E_F0 *var, bool cplx, int dim);

// Declares the derivative variables of the finite element function `name`
// (expression var, declared in `space`): one function per real parameter, one
// array of functions per array parameter. Returns the declaration code appended to res.
C_F0 declareFeShadows(const C_F0 &res0, const std::string &name, const E_F0 *var, C_F0 &space, bool cplx, int dim) {
  C_F0 res = res0;
  auto app = [&res](const C_F0 &x) { res = res.Empty() ? x : C_F0(res, x); };
  std::vector<std::string> names, tans;
  FeLeaf leaf;
  const int np = ff_ad_nparams();
  leaf.seed.resize(np);
  leaf.active.assign(np, false);
  leaf.zEpoch.assign(np, -1);
  leaf.zNonZero.assign(np, 1);
  C_F0 curdir(new E_AdCurDir(), atype<long>());
  for (int k = 0; k < np; k++) {
    std::string sn = ff_ad_shadow_name(name, ff_ad_param_name(k));
    if (lookupIdentifier(sn.c_str())) CompileError(" paramderiv: the derivative variable " + sn + " would hide an existing identifier ");
    if (!ff_ad_param_is_array(k)) {
      app(NewFEvariable(strdup(sn.c_str()), currentblock, space, cplx, dim));
      names.push_back(sn);
      tans.push_back(sn);
      if (dim == 2 && !cplx)
        for (size_t i = 0; i < sizeof(feOpList) / sizeof(feOpList[0]); i++) {
          C_F0 so;
          if (opOnKnown(sn, feOpList[i], so)) leaf.seed[k][feOpList[i]] = so.LeftValue();
        }
    }
    else if (dim != 2 || cplx) {
      warn(name + " is not a real function of a 2D space: no derivative array " + sn);
      names.push_back("");
      tans.push_back("");
    }
    else {
      std::string tn = "#tan_" + sn; // hidden: what the tangent solve writes into
      CC_F0 size;
      size = C_F0(new E_AdArrayN(const_cast<E_F0 *>(ff_ad_param_var(k))), atype<long>());
      app(NewFEarray(strdup(sn.c_str()), currentblock, space, size, cplx, dim));
      app(NewFEvariable(strdup(tn.c_str()), currentblock, space, cplx, dim));
      names.push_back(sn);
      tans.push_back(tn);
      if (ff_ad_param_base(k) == var) { // w itself is the parameter: w_w[i] = unit vector i, for good
        app(C_F0(new E_AdSeedUnit(const_cast<E_F0 *>(var), Find(sn.c_str()).LeftValue()), atype<void>()));
        leaf.active[k] = true;
      }
      // the element selected by the current direction: sn[ff_ad_curDir]
      C_F0 elem(Find(sn.c_str()), "[", curdir);
      for (size_t i = 0; i < sizeof(feOpList) / sizeof(feOpList[0]); i++) {
        C_F0 so;
        if (opOnKnownC(elem, feOpList[i], so)) leaf.seed[k][feOpList[i]] = so.LeftValue();
      }
    }
  }
  feShadows[name] = names;
  feTans[name] = tans;
  std::vector<Expression> ex;
  for (size_t k = 0; k < names.size(); k++) ex.push_back(names[k].empty() ? nullptr : Find(names[k].c_str()).LeftValue());
  feShadowExpr[var] = ex;
  feLeaf[var] = leaf;
  registerFeOps(name, var, cplx, dim);
  return res;
}

// dx(X), dy(X), X itself (used for F(x,y)), and the functions of the nodes `op(X)`
void registerFeOps(const std::string &name, const E_F0 *var, bool cplx, int dim) {
  if (dim == 2 && !cplx) {
    const int ops[3] = {Fem2D::op_dx, Fem2D::op_dy, Fem2D::op_id};
    for (int i = 0; i < 3; i++) {
      C_F0 own;
      if (opOnKnown(name, ops[i], own)) feOwn[var][ops[i]] = own.LeftValue();
    }
  }
  // the nodes `op(X)`: recognised by their function (the same for every 2D real function)
  if (feOps.empty() && dim == 2 && !cplx)
    for (size_t i = 0; i < sizeof(feOpList) / sizeof(feOpList[0]); i++) {
      C_F0 own;
      AdDesc ad;
      if (opOnKnown(name, feOpList[i], own) && own.LeftValue()->AdDescribe(ad) && ad.kind == AdDesc::FUNC1S && ad.fn)
        feOps[ad.fn] = feOpList[i];
    }
}

// a function listed in noderiv(...) before paramderiv: no derivative variables at all, but F(x,y)
// still needs its gradient when x or y depend on the parameters
void registerFeOff(const std::string &name, const E_F0 *var, bool cplx, int dim) {
  const int np = ff_ad_nparams();
  FeLeaf leaf;
  leaf.seed.resize(np);
  leaf.active.assign(np, false);
  leaf.zEpoch.assign(np, -1);
  leaf.zNonZero.assign(np, 0);
  leaf.off = true;
  feLeaf[var] = leaf;
  feShadowExpr[var] = std::vector<Expression>(np, nullptr);
  registerFeOps(name, var, cplx, dim);
}

} // namespace

C_F0 ff_ad_fe_existing(bool &any) {
  C_F0 res;
  any = false;
  std::vector<std::string> outer;
  for (size_t i = 0; i < feDecls.size(); i++) {
    FeDecl &r = feDecls[i];
    if (feShadowExpr.count(r.var)) continue;
    // still visible (not in a closed scope, not hidden by another variable of that name)?
    if (lookupIdentifier(r.name.c_str()) != r.var) continue;
    if (feOff.count(r.var)) {
      registerFeOff(r.name, r.var, r.cplx, r.dim);
      continue;
    }
    if (r.block != currentblock) { outer.push_back(r.name); continue; }
    res = declareFeShadows(res, r.name, r.var, r.space, r.cplx, r.dim);
    any = true;
  }
  if (!outer.empty()) {
    std::cerr << " paramderiv warning: finite element functions of an enclosing scope declared before paramderiv are not differentiated:";
    for (size_t i = 0; i < outer.size(); i++) std::cerr << ' ' << outer[i];
    std::cerr << std::endl;
  }
  return res;
}

namespace {
// does the derivative function of X for parameter k have a nonzero value? (tested once per epoch)
bool feNonZero(Stack s, const E_F0 *var, FeLeaf &L, int k) {
  if (ff_ad_param_is_array(k)) return true;
  if (L.zEpoch[k] == ff_ad_epoch) return L.zNonZero[k] != 0;
  bool nz = true;
  std::map<const E_F0 *, std::vector<Expression> >::const_iterator is = feShadowExpr.find(var);
  if (is != feShadowExpr.end() && (size_t)k < is->second.size() && is->second[k]) {
    pfer p = GetAny<pfer>((*is->second[k])(s));
    KN<double> *x = p.first ? p.first->x() : nullptr;
    nz = false;
    if (x)
      for (long i = 0; i < (long)x->N(); i++)
        if ((*x)[i] != 0.) {
          nz = true;
          break;
        }
  }
  L.zEpoch[k] = ff_ad_epoch;
  L.zNonZero[k] = nz;
  return nz;
}
}

bool ff_ad_is_fe_type(aType t) { return t == atype<pfer>(); }

bool ff_ad_fe_noderiv(const E_F0 *var) {
  bool found = false;
  for (size_t i = 0; i < feDecls.size(); i++)
    if (feDecls[i].var == var) found = true;
  if (!found) return false;
  feOff.insert(var);
  std::map<const E_F0 *, FeLeaf>::iterator il = feLeaf.find(var);
  if (il != feLeaf.end()) { // the derivative variables exist already: they stay empty
    il->second.off = true;
    il->second.active.assign(il->second.active.size(), false);
    std::vector<Expression> &ex = feShadowExpr[var];
    ex.assign(ex.size(), nullptr);
  }
  return true;
}

bool ff_ad_fe_leaf(Stack s, const void *fn, Expression a, int k, double &seed) {
  std::map<const void *, int>::const_iterator io = feOps.find(fn);
  if (io == feOps.end()) return false;
  std::map<const E_F0 *, FeLeaf>::iterator il = feLeaf.find(a);
  if (il == feLeaf.end() || il->second.off) return false;
  seed = 0.;
  if (k >= 0 && (size_t)k < il->second.active.size() && il->second.active[k] && feNonZero(s, a, il->second, k)) {
    std::map<int, Expression>::const_iterator ie = il->second.seed[k].find(io->second);
    if (ie != il->second.seed[k].end()) {
      seed = GetAny<double>((*ie->second)(s));
      ff_ad_feSeedPossible = true;
    }
  }
  return true;
}

void ff_ad_point_key(Stack s, double key[6], const void *&T) {
  const MeshPoint &mp = *MeshPointStack(s);
  key[0] = mp.P.x; key[1] = mp.P.y; key[2] = mp.P.z; key[3] = mp.N.x; key[4] = mp.N.y; key[5] = mp.N.z;
  T = mp.T;
}

bool ff_ad_is_integral(Expression e) { return dynamic_cast<const IntFunction<double> *>(e) != nullptr; }

namespace {
// the last point where a function was evaluated: its value, gradient and the located mesh point are shared by the
// walks of the different parameters (same point, same primal values)
struct PointCache {
  const E_F0 *fe;
  double x, y;
  long epoch;
  bool valid;
  double val, fx, fy;
  MeshPoint mp;
  PointCache() : fe(nullptr), x(0), y(0), epoch(-1), valid(false), val(0), fx(0), fy(0) {}
} pcache;
}

bool ff_ad_fe_point(Stack s, Expression fe, double x, double y, int k, bool grad, double &fx, double &fy, double &seed, double *val) {
  fx = fy = seed = 0.;
  std::map<const E_F0 *, FeLeaf>::iterator il = feLeaf.find(fe);
  if (il == feLeaf.end()) return false;
  std::map<const E_F0 *, std::map<int, Expression> >::const_iterator io = feOwn.find(fe);
  MeshPoint &mp = *MeshPointStack(s);
  MeshPoint mps = mp;
  if (pcache.valid && pcache.fe == fe && pcache.x == x && pcache.y == y && pcache.epoch == ff_ad_primalEpoch) {
    mp = pcache.mp;
  }
  else {
    mp.set(x, y, 0.0);
    pcache.valid = false;
    pcache.val = pcache.fx = pcache.fy = 0.;
    if (io != feOwn.end()) {
      std::map<int, Expression>::const_iterator ix = io->second.find(Fem2D::op_dx), iy = io->second.find(Fem2D::op_dy), ii = io->second.find(Fem2D::op_id);
      if (ii != io->second.end()) pcache.val = GetAny<double>((*ii->second)(s)); // locates the point (kept in mp.other)
      if (ix != io->second.end()) pcache.fx = GetAny<double>((*ix->second)(s));
      if (iy != io->second.end()) pcache.fy = GetAny<double>((*iy->second)(s));
    }
    pcache.fe = fe;
    pcache.x = x;
    pcache.y = y;
    pcache.epoch = ff_ad_primalEpoch;
    pcache.mp = mp;
    pcache.valid = true;
  }
  if (grad) {
    fx = pcache.fx;
    fy = pcache.fy;
  }
  if (val) *val = pcache.val;
  if (k >= 0 && !il->second.off && (size_t)k < il->second.active.size() && il->second.active[k] && feNonZero(s, fe, il->second, k)) {
    std::map<int, Expression>::const_iterator ie = il->second.seed[k].find(Fem2D::op_id);
    if (ie != il->second.seed[k].end()) {
      seed = GetAny<double>((*ie->second)(s));
      ff_ad_feSeedPossible = true;
    }
  }
  mp = mps;
  return true;
}

// X = rhs for a finite element function X: X_p = interpolation of d(rhs)/dp, evaluated before X changes
namespace {
class E_AdFeAssign : public E_F0 {
  Expression orig;
  aType origType;
  const E_F0 *var;                  // X
  std::vector<Expression> tangents; // the interpolations X_p = d(rhs)/dp
public:
  E_AdFeAssign(Expression o, aType ot, const E_F0 *v, const std::vector<Expression> &t) : orig(o), origType(ot), var(v), tangents(t) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    ff_ad_primalEpoch++;
    if (!ff_ad_noderiv(var))
      for (size_t i = 0; i < tangents.size(); i++) (*tangents[i])(s);
    ff_ad_epoch++;
    AnyType r = orig ? (*orig)(s) : Nothing; // no orig: the derivatives of a declaration's initial value
    ff_ad_primalEpoch++;
    return r;
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return origType; }
};
}

namespace {
// the interpolations X_p = d(rhs)/dp for the real parameters p, X being the finite element
// function `var`; false if X has no derivative functions or rhs is not a real expression
bool feTangents(const E_F0 *var, const C_F0 &rhs, std::vector<Expression> &tans) {
  if (feShadowExpr.find(var) == feShadowExpr.end()) return false;
  C_F0 rr = rhs.RightExp();
  if (!atype<double>()->CastingFrom(rr.left())) return false;
  if (feOff.count(var)) return true; // noderiv: no tangent, but the caches must see the new values
  std::string name;
  for (size_t i = 0; i < feDecls.size(); i++)
    if (feDecls[i].var == var) name = feDecls[i].name;
  if (name.empty()) return false;
  std::map<const E_F0 *, FeLeaf>::iterator il = feLeaf.find(var);
  C_F0 val = atype<double>()->CastTo(rr);
  const std::vector<std::string> &sn = feShadows[name];
  for (int k = 0; k < ff_ad_nparams(); k++) {
    if (ff_ad_param_is_array(k)) continue; // arrays: not followed (documented)
    if (k >= (int)sn.size() || sn[k].empty()) continue;
    C_F0 t = ff_ad_tangent_expr(val.LeftValue(), 1, k);
    C_F0 asg(TheOperators, "=", Find(sn[k].c_str()), t);
    tans.push_back(asg.LeftValue());
    if (il != feLeaf.end()) il->second.active[k] = true;
  }
  return true;
}
} // namespace

bool ff_ad_fe_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op, C_F0 &out) {
  if (!ff_ad_on() || strcmp(op, "=") != 0) return false;
  std::vector<Expression> tans;
  if (!feTangents(lhs.LeftValue(), rhs, tans)) return false;
  out = C_F0(new E_AdFeAssign(assign.LeftValue(), assign.left(), lhs.LeftValue(), tans), assign.left());
  return true;
}

C_F0 ff_ad_fedecl(const C_F0 &decl, const char *name, C_F0 &fespacetype, bool cplx, int dim, const C_F0 *init) {
  if (cplx || (dim != 2 && dim != 3)) return decl;
  const E_F0 *var = Find(name).LeftValue();
  FeDecl rec;
  rec.name = name;
  rec.var = var;
  rec.space = fespacetype;
  rec.cplx = cplx;
  rec.dim = dim;
  rec.block = currentblock;
  feDecls.push_back(rec);
  if (!ff_ad_on()) return decl;
  C_F0 res = declareFeShadows(decl, name, var, fespacetype, cplx, dim);
  std::vector<Expression> tans; // `Vh X = init;`: the derivative functions start from d(init)/dp
  if (init && feTangents(var, *init, tans))
    res = C_F0(res, C_F0(new E_AdFeAssign(nullptr, atype<void>(), var, tans), atype<void>()));
  return res;
}

void ff_ad_note_dofs(const C_F0 &res, const C_F0 &base) {
  if (res.NotNull() && base.NotNull()) dofNode[res.LeftValue()] = base.LeftValue();
}

namespace {
// X[] = rhs, then the derivative functions of X follow:
//   array parameter k:  rhs is that array -> X_k[i] = unit vector i; rhs is Y[] -> X_k[i] = Y_k[i]; else 0
//   real parameter:     rhs is Y[] -> X_p = Y_p; else X_p = 0
class E_AdDofAssign : public E_F0 {
  Expression orig;
  aType origType;
  Expression var;                 // X
  std::vector<Expression> shadow; // per parameter (null: none)
  std::vector<int> mode;          // per parameter: 0 zero, 1 identity, 2 copy from src[k] (real: the function Y_p)
  std::vector<Expression> src;    // per parameter: Y_k when mode is 2
public:
  E_AdDofAssign(Expression o, aType ot, Expression v, const std::vector<Expression> &sh, const std::vector<int> &m, const std::vector<Expression> &sr)
    : orig(o), origType(ot), var(v), shadow(sh), mode(m), src(sr) {}
  AnyType operator()(Stack s) const {
    ff_ad_epoch++;
    ff_ad_primalEpoch++;
    AnyType r = (*orig)(s);
    ff_ad_primalEpoch++;
    pfer xf = GetAny<pfer>((*var)(s));
    const long nd = (long)xf.first->newVh()->NbOfDF;
    for (size_t k = 0; k < shadow.size(); k++) {
      if (!shadow[k] || ff_ad_noderiv(var)) continue;
      if (!ff_ad_param_is_array((int)k)) { // a real parameter: zero, if the function exists
        pfer sf = GetAny<pfer>((*shadow[k])(s));
        KN<double> *y = nullptr;
        if (mode[k] == 2) y = GetAny<pfer>((*src[k])(s)).first->x();
        if (y && y->N() == nd) {
          KN<double> t(*y);
          *sf.first = t;
        }
        else if (sf.first->x()) *sf.first->x() = 0.;
        continue;
      }
      const long n = (long)GetAny<KN<double> *>((*ff_ad_param_var((int)k))(s))->N();
      pferarray arr = GetAny<pferarray>((*shadow[k])(s));
      if (arr.first->N != n) ExecError("paramderiv: derivative array not as long as the parameter array");
      if (mode[k] == 1 && n != nd) ExecError("paramderiv: X[] = a with a and X of different sizes: no derivative");
      pferarray from;
      if (mode[k] == 2) from = GetAny<pferarray>((*src[k])(s));
      for (long i = 0; i < n; i++) {
        FEbase<double, v_fes> *dst = *(*arr.first)[(int)i];
        KN<double> t(nd);
        t = 0.;
        if (mode[k] == 1) t[i] = 1.;
        else if (mode[k] == 2 && from.first->N == n) {
          KN<double> *y = (*(*from.first)[(int)i])->x();
          if (y && y->N() == nd) t = *y;
        }
        *dst = t;
      }
    }
    return r;
  }
  bool ReadOnly() const { return false; }
  operator aType() const { return origType; }
};
} // namespace

bool ff_ad_dof_assign(const C_F0 &assign, const C_F0 &lhs, const C_F0 &rhs, const char *op, C_F0 &out) {
  if (!ff_ad_on() || strcmp(op, "=") != 0) return false;
  std::map<const E_F0 *, const E_F0 *>::const_iterator il = dofNode.find(lhs.LeftValue());
  if (il == dofNode.end()) return false;
  const E_F0 *var = il->second;
  std::map<const E_F0 *, std::vector<Expression> >::const_iterator is = feShadowExpr.find(var);
  if (is == feShadowExpr.end()) return false; // a function without derivatives (declared in an enclosing scope)
  const int np = ff_ad_nparams();
  std::vector<int> mode(np, 0);
  std::vector<Expression> src(np, nullptr);
  const E_F0 *rv = rhs.LeftValue();
  const int pk = ff_ad_param_index(const_cast<E_F0 *>(rv)); // X[] = a
  std::map<const E_F0 *, const E_F0 *>::const_iterator ir = dofNode.find(rv); // X[] = Y[]
  const bool known = (pk >= 0) || ir != dofNode.end();
  for (int k = 0; k < np; k++) {
    if (!is->second[k]) continue;
    if (!ff_ad_param_is_array(k)) { // real parameter: X[] = Y[] copies Y_p (Y may get it later, in a loop)
      if (ir == dofNode.end()) continue;
      std::map<const E_F0 *, std::vector<Expression> >::const_iterator iy = feShadowExpr.find(ir->second);
      if (iy != feShadowExpr.end() && iy->second[k] && !feOff.count(var)) {
        mode[k] = 2;
        src[k] = iy->second[k];
        feLeaf[var].active[k] = true;
      }
      continue;
    }
    if (ff_ad_param_base(k) == var) { // the dofs of X are parameter k: X_k stays the identity
      mode[k] = 1;
      feLeaf[var].active[k] = true;
    }
    else if (k == pk) {
      mode[k] = 1;
      feLeaf[var].active[k] = true;
    }
    else if (ir != dofNode.end()) {
      std::map<const E_F0 *, std::vector<Expression> >::const_iterator iy = feShadowExpr.find(ir->second);
      std::map<const E_F0 *, FeLeaf>::const_iterator ly = feLeaf.find(ir->second);
      if (iy != feShadowExpr.end() && iy->second[k] && ly != feLeaf.end() && ly->second.active[k]) {
        mode[k] = 2;
        src[k] = iy->second[k];
        feLeaf[var].active[k] = true;
      }
    }
  }
  // a right-hand side that is not an array parameter or the dofs of a function: its dependence on
  // the parameters is not followed (constants, interpolations, ...)
  if (!known && getenv("FF_AD_TRACE")) std::cerr << "ffad: X[] = " << typeid(*rv).name() << " is treated as independent of the parameters" << std::endl;
  out = C_F0(new E_AdDofAssign(assign.LeftValue(), assign.left(), const_cast<E_F0 *>(var), is->second, mode, src), assign.left());
  return true;
}

void ff_ad_solve_tangents(const Problem *primal, const C_args *ca, const ListOfId &l, size_t &top) {
  if (!ff_ad_on()) return;
  // unknowns: the first half of the plain identifiers u1,..,v1,..
  std::vector<int> plain;
  for (size_t i = 0; i < l.size(); i++) {
    if (l[i].array) {
      warn("solve with array arguments: no derivative variables are computed");
      return;
    }
    if (l[i].r == 0 && l[i].re == 0) plain.push_back((int)i);
  }
  if (plain.size() % 2) return;
  const size_t N = plain.size() / 2;
  std::vector<std::string> unknown(N);
  std::vector<const E_F0 *> uvar(N);
  size_t nOff = 0;
  for (size_t i = 0; i < N; i++) {
    uvar[i] = lookupIdentifier(l[plain[i]].id);
    if (uvar[i] && feOff.count(uvar[i])) nOff++;
  }
  if (nOff) {
    if (nOff == N) return; // noderiv: no derivative problems
    CompileError(" noderiv: list all the unknowns of a solve / problem, or none of them ");
  }
  for (size_t i = 0; i < N; i++) {
    unknown[i] = l[plain[i]].id;
    if (!ff_ad_fe_shadows(unknown[i])) {
      warn("solve for " + unknown[i] + ": it was declared before paramderiv in an enclosing scope, so it has no derivative variables");
      return;
    }
    const std::vector<std::string> &tn = feTans[unknown[i]];
    for (size_t k = 0; k < tn.size(); k++)
      if (tn[k].empty()) {
        warn("solve for " + unknown[i] + ": it is not a real function of a 2D space, no derivative is computed for " + ff_ad_param_name((int)k));
        return;
      }
  }
  TanSet ts;
  ts.unknowns = uvar;
  ts.outs.resize(ff_ad_nparams());
  for (int k = 0; k < ff_ad_nparams(); k++) {
    ListOfId lk(l);
    for (size_t i = 0; i < N; i++) lk[plain[i]].id = strdup(feTans[unknown[i]][k].c_str());
    C_args *nc = new C_args();
    bool ok = true;
    for (list<C_F0>::const_iterator t = ca->largs.begin(); t != ca->largs.end() && ok; ++t) {
      Expression e = t->LeftValue();
      aType r = t->left();
      if (r == atype<const FormBilinear *>()) {
        const FormBilinear *bb = dynamic_cast<const FormBilinear *>(e);
        nc->largs.push_back(*t); // a(du, v)
        Ftest *ft = new Ftest;
        for (size_t j = 0; j < bb->b->v.size() && ok; j++) {
          const MGauche &mg = bb->b->v[j].first.first;
          const MDroit &md = bb->b->v[j].first.second;
          if (mg.first < 0 || (size_t)mg.first >= N) { ok = false; break; }
          C_F0 opu;
          if (!opOnKnown(unknown[mg.first], mg.second, opu)) { ok = false; break; }
          C_F0 prod(TheOperators, "*", diffCoef(bb->b->v[j].second, k), opu);
          ft->v.push_back(std::make_pair(md, prod)); // da/dp (u, v)
        }
        if (ok) nc->largs.push_back(C_F0(new FormLinear(bb->di, ft), atype<const FormLinear *>()));
      }
      else if (r == atype<const FormLinear *>()) {
        const FormLinear *ll = dynamic_cast<const FormLinear *>(e);
        Ftest *ft = new Ftest;
        for (size_t j = 0; j < ll->l->v.size(); j++)
          ft->v.push_back(std::make_pair(ll->l->v[j].first, diffCoef(ll->l->v[j].second, k)));
        nc->largs.push_back(C_F0(new FormLinear(ll->di, ft), atype<const FormLinear *>())); // dl/dp (v)
      }
      else if (r == atype<const BC_set *>()) {
        BC_set *bc = new BC_set(*dynamic_cast<const BC_set *>(e));
        for (size_t j = 0; j < bc->bc.size(); j++) {
          if (bc->complextype) { ok = false; break; }
          bc->bc[j].second = ff_ad_tangent_expr(bc->bc[j].second, 1, k).LeftValue(); // dg/dp
        }
        nc->largs.push_back(C_F0(bc, r));
      }
      else ok = false;
    }
    if (!ok) {
      warn("this solve uses terms that cannot be differentiated yet: no derivative variables are computed");
      return;
    }
    ts.probs.push_back(new Problem(nc, lk, top));
    if (ff_ad_param_is_array(k))
      for (size_t i = 0; i < N; i++) {
        TanSet::Out o;
        o.tan = Find(feTans[unknown[i]][k].c_str()).LeftValue();
        o.arr = Find(feShadows[unknown[i]][k].c_str()).LeftValue();
        ts.outs[k].push_back(o);
      }
  }
  // from now on the unknowns carry derivatives: coefficients of later solves that contain them use them
  for (size_t i = 0; i < N; i++) {
    std::map<const E_F0 *, FeLeaf>::iterator il = feLeaf.find(lookupIdentifier(unknown[i].c_str()));
    if (il != feLeaf.end() && !il->second.off)
      for (size_t k = 0; k < il->second.active.size(); k++) il->second.active[k] = true;
  }
  tangents[primal] = ts;
}

void ff_ad_init_tangents(const Problem *primal, Stack s) {
  std::map<const Problem *, TanSet>::const_iterator it = tangents.find(primal);
  if (it == tangents.end() || it->second.off()) return;
  for (size_t i = 0; i < it->second.probs.size(); i++) it->second.probs[i]->init(s);
}

namespace {
// Derivatives with respect to every element of the array parameter k: the tangent problem is
// solved once per element, the current direction selecting X_a[i] in the coefficients.
void runArrayParam(const TanSet &ts, int k, Stack s) {
  KN<double> *pa = GetAny<KN<double> *>((*ff_ad_param_var(k))(s));
  const long n = pa ? (long)pa->N() : 0L;
  std::vector<std::pair<pfer, pferarray> > io;
  for (size_t j = 0; j < ts.outs[k].size(); j++) {
    io.push_back(std::make_pair(GetAny<pfer>((*ts.outs[k][j].tan)(s)), GetAny<pferarray>((*ts.outs[k][j].arr)(s))));
    if (io.back().second.first->N != n)
      ExecError("paramderiv: the derivative array is not as long as the parameter array (it was resized?)");
  }
  // n solves: keep the solver's per-solve report quiet (restored even if a solve fails)
  const long verbosityAtStart = verbosity;
  if (verbosity < 10) verbosity = 0;
  try {
    for (long i = 0; i < n; i++) {
      ff_ad_curDir = i;
      ff_ad_epoch++;
      (*ts.probs[k])(s);
      for (size_t j = 0; j < io.size(); j++) {
        KN<double> *tx = io[j].first.first->x();
        if (!tx) continue;
        FEbase<double, v_fes> *dst = *(*io[j].second.first)[(int)i];
        *dst = *tx;
      }
    }
  } catch (...) {
    verbosity = verbosityAtStart;
    ff_ad_curDir = 0;
    throw;
  }
  verbosity = verbosityAtStart;
  ff_ad_curDir = 0;
}
} // namespace

void ff_ad_run_tangents(const Problem *primal, Stack s) {
  std::map<const Problem *, TanSet>::const_iterator it = tangents.find(primal);
  if (it == tangents.end()) return;
  ff_ad_primalEpoch++; // the primal solve has just changed the unknowns
  if (it->second.off()) { ff_ad_epoch++; return; }
  for (size_t i = 0; i < it->second.probs.size(); i++) {
    ff_ad_epoch++;
    if (ff_ad_param_is_array((int)i)) runArrayParam(it->second, (int)i, s);
    else (*it->second.probs[i])(s);
  }
  ff_ad_epoch++;
}

void ff_ad_destroy_tangents(const Problem *primal, Stack s) {
  std::map<const Problem *, TanSet>::const_iterator it = tangents.find(primal);
  if (it == tangents.end() || it->second.off()) return;
  for (size_t i = 0; i < it->second.probs.size(); i++) it->second.probs[i]->destroy(s);
}

// u_p for a finite element function u and a parameter p: the derivative function
// (a real p), or the array of derivative functions u_a[i] = du/da[i] (a an array)
namespace {
class OneOperatorDerivFE : public OneOperator {
public:
  OneOperatorDerivFE() : OneOperator(atype<pfer>(), atype<pfer>(), atype<double *>()) {}
  E_F0 *code(const basicAC_F0 &args) const {
    const int k = ff_ad_param_index(args[1].LeftValue());
    if (k < 0) CompileError(" u_p: p must be one of the parameters of paramderiv(...) ");
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = feShadowExpr.find(args[0].LeftValue());
    if (it == feShadowExpr.end() || !it->second[k])
      CompileError(" u_p: this function has no derivative (listed in noderiv, declared before paramderiv in an enclosing scope, or not a scalar real function) ");
    return it->second[k];
  }
};

class OneOperatorDerivFEArray : public OneOperator {
public:
  OneOperatorDerivFEArray() : OneOperator(atype<pferarray>(), atype<pfer>(), atype<KN<double> *>()) {}
  E_F0 *code(const basicAC_F0 &args) const {
    const int k = ff_ad_param_index(args[1].LeftValue());
    if (k < 0 || !ff_ad_param_is_array(k)) CompileError(" u_a: a must be a real[int] given to paramderiv(...) ");
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = feShadowExpr.find(args[0].LeftValue());
    if (it == feShadowExpr.end() || !it->second[k])
      CompileError(" u_a: this function has no derivative array (listed in noderiv, declared before paramderiv in an enclosing scope, or not a 2D scalar real function) ");
    return it->second[k];
  }
};

// u_w for paramderiv(w[], ...): the array of derivatives with respect to the dofs of w
class OneOperatorDerivFEofFE : public OneOperator {
public:
  OneOperatorDerivFEofFE() : OneOperator(atype<pferarray>(), atype<pfer>(), atype<pfer>()) {}
  E_F0 *code(const basicAC_F0 &args) const {
    const int k = ff_ad_param_index(args[1].LeftValue());
    if (k < 0 || !ff_ad_param_base(k)) CompileError(" u_w: w must be a finite element function whose dofs w[] were given to paramderiv(...) ");
    std::map<const E_F0 *, std::vector<Expression> >::const_iterator it = feShadowExpr.find(args[0].LeftValue());
    if (it == feShadowExpr.end() || !it->second[k])
      CompileError(" u_w: this function has no derivative array (listed in noderiv, declared before paramderiv in an enclosing scope, or not a 2D scalar real function) ");
    return it->second[k];
  }
};
}

// ---------------------------------------------------------------- integrals
namespace Fem2D {
void Expandsetoflab(Stack stack, const CDomainOfIntegration &di, set< int > &setoflab, bool &all);
}

namespace {
std::map<std::pair<const E_F0 *, int>, const IntFunction<double> *> intClones;
}

bool ff_ad_integral_tangent(Stack s, Expression e, double &value, std::vector<std::vector<double> > &tan) {
  const IntFunction<double> *I = dynamic_cast<const IntFunction<double> *>(e);
  if (!I) return false;
  value = GetAny<double>((*e)(s));
  const int np = ff_ad_nparams();
  tan.assign(np, std::vector<double>());
  const CDomainOfIntegration &di = *I->di;
  const bool plain = di.d == 2 && !di.islevelset() && !di.withmap() &&
                     (di.kind == CDomainOfIntegration::int2d || di.kind == CDomainOfIntegration::int1d ||
                      di.kind == CDomainOfIntegration::intalledges);
  std::vector<int> arrays;
  for (int k = 0; k < np; k++) {
    if (ff_ad_param_is_array(k)) {
      arrays.push_back(k);
      continue;
    }
    // a real parameter: the integral of the tangent of the integrand (same quadrature)
    std::pair<const E_F0 *, int> key(e, k);
    std::map<std::pair<const E_F0 *, int>, const IntFunction<double> *>::const_iterator it = intClones.find(key);
    if (it == intClones.end())
      it = intClones.insert(std::make_pair(key, new IntFunction<double>(I->di, ff_ad_tangent_expr(I->fonc, 1, k).LeftValue()))).first;
    tan[k].assign(1, GetAny<double>((*it->second)(s)));
  }
  if (arrays.empty()) return true;
  if (!plain) {
    warn("the derivative of an integral with respect to an array parameter is available for int2d, int1d and intalledges on 2D meshes only: treated as constant");
    for (size_t j = 0; j < arrays.size(); j++) {
      const long n = (long)GetAny<KN<double> *>((*ff_ad_param_var(arrays[j]))(s))->N();
      tan[arrays[j]].assign(n, 0.);
    }
    return true;
  }
  std::vector<long> nn(arrays.size());
  for (size_t j = 0; j < arrays.size(); j++) {
    nn[j] = (long)GetAny<KN<double> *>((*ff_ad_param_var(arrays[j]))(s))->N();
    tan[arrays[j]].assign(nn[j], 0.);
  }
  MeshPoint mp = *MeshPointStack(s);
  StackOfPtr2Free *wsptr2free = WhereStackOfPtr2Free(s);
  const size_t swsptr2free = wsptr2free->size();
  set<int> setoflab;
  bool all = true;
  Fem2D::Expandsetoflab(s, di, setoflab, all);
  const Mesh &Th = *GetAny<pmesh>((*di.Th)(s));
  AdPointGrad g;
  // one evaluation point: partial derivatives, then accumulation of weight*d(f)/d(a_k[i]) for every array parameter
  auto point = [&](double weight) {
    g.run(s, I->fonc);
    for (size_t j = 0; j < arrays.size(); j++) g.accumulate(s, arrays[j], nn[j], weight, &tan[arrays[j]][0]);
  };
  if (di.kind == CDomainOfIntegration::int2d) {
    const Fem2D::QuadratureFormular &FI = di.FIT(s);
    for (int t = 0; t < Th.nt; t++) {
      const Triangle &K(Th[t]);
      if (all || setoflab.find(K.lab) != setoflab.end())
        for (int npi = 0; npi < FI.n; npi++) {
          QuadraturePoint pi(FI[npi]);
          MeshPointStack(s)->set(Th, K(pi), pi, K, K.lab);
          point(K.area * pi.a);
        }
      wsptr2free->clean(swsptr2free);
    }
  }
  else if (di.kind == CDomainOfIntegration::int1d) { // boundary edges
    const Fem2D::QuadratureFormular1d &FI = di.FIE(s);
    for (int e = 0; e < Th.neb; e++) {
      if (all || setoflab.find(Th.bedges[e].lab) != setoflab.end()) {
        int ie, i = Th.BoundaryElement(e, ie);
        const Triangle &K(Th[i]);
        R2 E = K.Edge(ie);
        double le = sqrt((E, E));
        R2 PA(TriangleHat[VerticesOfTriangularEdge[ie][0]]), PB(TriangleHat[VerticesOfTriangularEdge[ie][1]]);
        for (int npi = 0; npi < FI.n; npi++) {
          QuadratureFormular1dPoint pi(FI[npi]);
          double sa = pi.x, sb = 1. - sa;
          R2 Pt(PA * sa + PB * sb);
          MeshPointStack(s)->set(Th, K(Pt), Pt, K, Th.bedges[e].lab, R2(E.y, -E.x) / le, ie);
          point(le * pi.a);
        }
      }
      wsptr2free->clean(swsptr2free);
    }
  }
  else { // intalledges: every edge of every triangle
    const Fem2D::QuadratureFormular1d &FI = di.FIE(s);
    for (int i = 0; i < Th.nt; i++) {
      if (all || setoflab.find(Th[i].lab) != setoflab.end()) {
        for (int ie = 0; ie < 3; ie++) {
          const Triangle &K(Th[i]);
          int e0 = VerticesOfTriangularEdge[ie][0];
          int e1 = VerticesOfTriangularEdge[ie][1];
          int i1 = Th(K[e0]), i2 = Th(K[e1]);
          BoundaryEdge *be = Th.TheBoundaryEdge(i1, i2);
          int lab = be ? be->lab : notaregion;
          R2 E = K.Edge(ie);
          double le = sqrt((E, E));
          R2 PA(TriangleHat[e0]), PB(TriangleHat[e1]);
          for (int npi = 0; npi < FI.n; npi++) {
            QuadratureFormular1dPoint pi(FI[npi]);
            double sa = pi.x, sb = 1. - sa;
            R2 Pt(PA * sa + PB * sb);
            MeshPointStack(s)->set(Th, K(Pt), Pt, K, lab, R2(E.y, -E.x) / le, ie);
            point(le * pi.a);
          }
        }
      }
      wsptr2free->clean(swsptr2free);
    }
  }
  *MeshPointStack(s) = mp;
  if (getenv("FF_AD_TRACE"))
    for (size_t j = 0; j < arrays.size(); j++) {
      double sm = 0;
      for (size_t i = 0; i < tan[arrays[j]].size(); i++) sm += tan[arrays[j]][i];
      std::cerr << "ffad integral: param " << arrays[j] << " sum of tangent " << sm << " value " << value << std::endl;
    }
  return true;
}

namespace {
// X_u for a real X and an array parameter given as a real[int] or as w[] (a finite element function w)
class OneOperatorDerivRealArray : public OneOperator {
public:
  OneOperatorDerivRealArray(aType pt) : OneOperator(atype<KN<double> *>(), atype<double *>(), pt) {}
  E_F0 *code(const basicAC_F0 &args) const {
    const int k = ff_ad_param_index(args[1].LeftValue());
    if (k < 0 || !ff_ad_param_is_array(k)) CompileError(" X_p: p must be an array parameter of paramderiv(...) ");
    Expression sh = ff_ad_real_shadow(args[0].LeftValue(), k);
    if (!sh) CompileError(" X_p: this real has no derivative array (declared in an outer scope before paramderiv?) ");
    return sh;
  }
};
}

void ff_ad_register_fem() {
  TheOperators->Add("_", new OneOperatorDerivRealArray(atype<KN<double> *>()));
  TheOperators->Add("_", new OneOperatorDerivRealArray(atype<pfer>()));
  TheOperators->Add("_", new OneOperatorDerivFEofFE());
  TheOperators->Add("_", new OneOperatorDerivFE());
  TheOperators->Add("_", new OneOperatorDerivFEArray());
}
