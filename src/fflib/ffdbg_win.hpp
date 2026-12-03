// Windows side of the VSCode debug channel (see AFunction.cpp): the interpreter
// is the client of a named pipe the debug adapter listens on. Kept in its own
// file so that <windows.h> and its macros stay away from the FreeFEM headers.
#ifndef FFDBG_WIN_HPP_
#define FFDBG_WIN_HPP_
#ifdef _WIN32
#include <string>
#include <cstddef>
#include <cstdint>

intptr_t ffdbg_win_connect(const char *pipeName);              // -1 on failure
bool ffdbg_win_write(intptr_t h, const char *data, size_t n);  // false: the adapter is gone
long ffdbg_win_read(intptr_t h, char *buf, size_t n);          // blocks; <= 0: the adapter is gone
bool ffdbg_win_readable(intptr_t h);                           // a read would not block
void ffdbg_win_close(intptr_t h);
long ffdbg_win_pid();
void ffdbg_win_unsetenv(const char *name);
// one spelling per file: absolute, backslashes, the case found on disk
std::string ffdbg_win_canon(const std::string &name, bool *regularFile);
#endif
#endif
