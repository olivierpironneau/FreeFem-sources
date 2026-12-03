// See ffdbg_win.hpp.
#ifdef _WIN32
#include <windows.h>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include "ffdbg_win.hpp"

intptr_t ffdbg_win_connect(const char *pipeName) {
  for (int attempt = 0; attempt < 2; ++attempt) {
    HANDLE h = CreateFileA(pipeName, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
    if (h != INVALID_HANDLE_VALUE) return reinterpret_cast<intptr_t>(h); // not inherited by children
    if (GetLastError() != ERROR_PIPE_BUSY || !WaitNamedPipeA(pipeName, 5000)) break;
  }
  return -1;
}

bool ffdbg_win_write(intptr_t h, const char *data, size_t n) {
  while (n) {
    DWORD done = 0;
    if (!WriteFile(reinterpret_cast<HANDLE>(h), data, (DWORD)n, &done, NULL) || !done) return false;
    data += done;
    n -= done;
  }
  return true;
}

long ffdbg_win_read(intptr_t h, char *buf, size_t n) {
  DWORD done = 0;
  if (!ReadFile(reinterpret_cast<HANDLE>(h), buf, (DWORD)n, &done, NULL)) return -1;
  return (long)done;
}

bool ffdbg_win_readable(intptr_t h) {
  DWORD avail = 0;
  // a broken pipe counts as readable: the read then reports it
  if (!PeekNamedPipe(reinterpret_cast<HANDLE>(h), NULL, 0, NULL, &avail, NULL)) return true;
  return avail > 0;
}

void ffdbg_win_close(intptr_t h) { CloseHandle(reinterpret_cast<HANDLE>(h)); }
long ffdbg_win_pid() { return (long)GetCurrentProcessId(); }

void ffdbg_win_unsetenv(const char *name) {
  _putenv_s(name, "");
  SetEnvironmentVariableA(name, NULL);
}

std::string ffdbg_win_canon(const std::string &name, bool *regularFile) {
  const DWORD a = GetFileAttributesA(name.c_str());
  const bool reg = a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
  if (regularFile) *regularFile = reg;
  if (!reg) return name;
  char buf[4096];
  std::string r;
  HANDLE h = CreateFileA(name.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h != INVALID_HANDLE_VALUE) { // follows links and gives the on-disk case
    const DWORD n = GetFinalPathNameByHandleA(h, buf, sizeof buf, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n > 0 && n < sizeof buf) r.assign(buf, n);
    CloseHandle(h);
    if (r.compare(0, 8, "\\\\?\\UNC\\") == 0) {
      // A drive path that leads to a network share (a mapped drive, Parallels' C:\Mac\Home)
      // keeps its spelling: VSCode refuses to open the \\server\... form.
      const bool givenAsUnc = name.size() > 1 && (name[0] == '\\' || name[0] == '/') && (name[1] == '\\' || name[1] == '/');
      if (givenAsUnc) r = "\\\\" + r.substr(8);
      else r.clear();
    }
    else if (r.compare(0, 4, "\\\\?\\") == 0) r = r.substr(4);
  }
  if (r.empty()) { // some network file systems cannot say
    const DWORD n = GetFullPathNameA(name.c_str(), sizeof buf, buf, NULL);
    if (n > 0 && n < sizeof buf) r.assign(buf, n);
    else r = name;
    if (r.size() > 1 && r[1] == ':') r[0] = (char)toupper((unsigned char)r[0]);
  }
  return r;
}
#endif
