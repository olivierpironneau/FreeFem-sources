/****************************************************************************/
/* This file is part of FreeFEM.                                            */
/*                                                                          */
/* FreeFEM is free software: you can redistribute it and/or modify          */
/* it under the terms of the GNU Lesser General Public License as           */
/* published by the Free Software Foundation, either version 3 of           */
/* the License, or (at your option) any later version.                      */
/*                                                                          */
/* FreeFEM is distributed in the hope that it will be useful,               */
/* but WITHOUT ANY WARRANTY; without even the implied warranty of           */
/* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the            */
/* GNU Lesser General Public License for more details.                      */
/*                                                                          */
/* You should have received a copy of the GNU Lesser General Public License */
/* along with FreeFEM. If not, see <http://www.gnu.org/licenses/>.          */
/****************************************************************************/
// SUMMARY : macOS-only "pause()" — opens a native dialog with a single
//           "Continue" button and blocks script execution until it's clicked
// LICENSE : LGPLv3

/* clang-format off */
//ff-c++-LIBRARY-dep:
//ff-c++-cpp-dep:
/* clang-format on */

#include <ff++.hpp>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace std;

// FreeFEM's plugin build has no "function with no parameters" helper of its
// own (see plugin/seq/shell.cpp / myfunction.cpp, which each define their own
// copy of this same small adapter) — Stack-only, no mesh/argument needed.
template< class R >
class OneOperator0s : public OneOperator {
  class E_F0_F : public E_F0mps {
   public:
    typedef R (*func)(Stack stack);
    func f;
    E_F0_F(func ff) : f(ff) {}
    AnyType operator( )(Stack stack) const { return SetAny< R >(f(stack)); }
  };
  typedef R (*func)(Stack);
  func f;

 public:
  E_F0 *code(const basicAC_F0 &) const { return new E_F0_F(f); }
  OneOperator0s(func ff) : OneOperator(map_type[typeid(R).name( )]), f(ff) {}
};

static string AppleScriptEscape(const string &s) {
  string out;
  out.reserve(s.size( ));
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

// Blocks until the dialog is dismissed. Returns 0 on success (Continue
// clicked), non-zero if osascript itself failed to run.
static long ShowContinueDialog(const string &message) {
  string script = "display dialog \"" + AppleScriptEscape(message) +
                   "\" buttons {\"Continue\"} default button \"Continue\" " +
                   "with title \"FreeFEM\" with icon note";

  pid_t pid = fork( );
  if (pid < 0) {
    cerr << "pause: fork failed" << endl;
    return -1;
  }
  if (pid == 0) {
    execl("/usr/bin/osascript", "osascript", "-e", script.c_str( ), (char *)nullptr);
    _exit(127);    // execl only returns on failure
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    cerr << "pause: waitpid failed" << endl;
    return -1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static long ff_pause_default(Stack) { return ShowContinueDialog("Execution paused."); }

static long ff_pause_msg(string *msg) {
  return ShowContinueDialog(msg && !msg->empty( ) ? *msg : "Execution paused.");
}

static void Load_Init( ) {
  Global.Add("pause", "(", new OneOperator0s< long >(ff_pause_default));
  Global.Add("pause", "(", new OneOperator1< long, string * >(ff_pause_msg));
}

LOADFUNC(Load_Init);
