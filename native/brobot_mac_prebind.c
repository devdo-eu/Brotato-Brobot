/* Brobot for macOS: the file the bridge starts as the CPU player process (`Brobot --policy v --port p ...`).
 *
 * Why a native starter: on macOS a non-blocking connect to a localhost port nobody listens on yet fails, and the next
 * connect() on that same socket returns EISCONN, which Godot 3 reads as "connected". The bridge then sends its hello
 * before Python listens, gets no reply, counts a failed start and restarts Brobot on the next port. A shell script
 * named Brobot (exec python) loses this race every time on macOS (measured). To fix it without changing
 * brobot_main.py, this tiny program is the Brobot file: it binds and listens on 127.0.0.1:<port> within a few
 * milliseconds, then execs Python with the listening fd in the environment variable BROBOT_MAC_LISTEN_FD.
 * brobot_mac.py hands that socket to the first server socket that run.py creates. A fix on the bridge side would make
 * this starter unnecessary.
 *
 * Built by start_brobot_mac.sh with clang -O2 -Wall and three defines (absolute paths as C string literals):
 *   -DPYTHON  the Python 3 interpreter
 *   -DSHIM    brobot_mac.py
 *   -DENTRY   brobot_main.py
 * It runs: PYTHON -E SHIM ENTRY <the arguments the bridge gave>
 * Logs (--log) are written by brobot_main.py itself, to ~/BrotatoBrobot/runs. */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char **argv) {
    int port = 0;
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], "--port") == 0) port = atoi(argv[i + 1]);
    if (port > 0 && port < 65536) {
        int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
        struct sockaddr_in a;
        memset(&a, 0, sizeof a);
        a.sin_family = AF_INET;
        a.sin_port = htons((unsigned short)port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (fd >= 0) setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); /* as run.py does off Windows */
        if (fd >= 0 && bind(fd, (struct sockaddr *)&a, sizeof a) == 0 && listen(fd, 8) == 0) {
            char v[16];
            snprintf(v, sizeof v, "%d", fd);
            setenv("BROBOT_MAC_LISTEN_FD", v, 1);
        } else if (fd >= 0) {
            close(fd); /* port taken: Python binds itself and fails as before, the bridge moves on */
        }
    }
    char **av = calloc((size_t)argc + 4, sizeof *av);
    int k = 0;
    av[k++] = PYTHON;
    av[k++] = "-E";
    av[k++] = SHIM;
    av[k++] = ENTRY;
    for (int i = 1; i < argc; i++) av[k++] = argv[i];
    av[k] = NULL;
    execv(PYTHON, av);
    perror("Brobot: exec python");
    return 127;
}
