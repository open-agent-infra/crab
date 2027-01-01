/*
 * crab_init.c - Tiny statically linked subreaper PID 1 for Crab sandboxes.
 *
 * Responsibilities:
 *   1. Block SIGCHLD, SIGTERM, and SIGINT via rt_sigprocmask(SIG_BLOCK).
 *      Because blocked signals are never discarded by the kernel even for
 *      PID 1 (SIGNAL_UNKILLABLE), SIGTERM/SIGINT are reliably queued.
 *   2. Receive signals synchronously through signalfd4(SFD_CLOEXEC), which
 *      CRIU dumps and restores natively and consumes 0% CPU and zero dirty
 *      pages while idle.
 *   3. Drain exited children via bounded batches of wait4(-1, &status,
 *      WNOHANG, NULL), checking rt_sigpending between batches so continuous
 *      child exits never delay SIGTERM/SIGINT shutdown while coalesced
 *      SIGCHLD never strands unreaped zombies.
 *   4. Exit cleanly with status 0 on SIGTERM or SIGINT so `runc kill TERM`
 *      terminates the sandbox in milliseconds instead of waiting for the
 *      SIGKILL grace window.
 *
 * Build (Linux x86_64 / aarch64, zero libc dependency):
 *   cc -nostdlib -static -Os -fno-stack-protector \
 *      -fno-asynchronous-unwind-tables -Wl,--build-id=sha1 \
 *      crab_init.c -o crab-init
 */

#if !defined(CRAB_INIT_LIBC) && (defined(__x86_64__) || defined(__aarch64__))

#define CRAB_SIGINT           2
#define CRAB_SIGTERM          15
#define CRAB_SIGCHLD          17
#define CRAB_SIG_BLOCK        0
#define CRAB_WNOHANG          1
#define CRAB_EINTR            4
#define CRAB_EAGAIN           11
#define CRAB_SFD_CLOEXEC      02000000
#define CRAB_SIGSET_SIZE      8
#define CRAB_REAP_BATCH_LIMIT 64

#if defined(__x86_64__)

#define CRAB_SYS_read           0
#define CRAB_SYS_rt_sigprocmask 14
#define CRAB_SYS_wait4          61
#define CRAB_SYS_rt_sigpending  127
#define CRAB_SYS_exit_group     231
#define CRAB_SYS_signalfd4      289

static inline long crab_syscall1(long n, long a1) {
    long ret;
    __asm__ volatile(
        "syscall"
        : "=a"(ret)
        : "a"(n), "D"(a1)
        : "rcx", "r11", "memory"
    );
    return ret;
}

static inline long crab_syscall2(long n, long a1, long a2) {
    long ret;
    __asm__ volatile(
        "syscall"
        : "=a"(ret)
        : "a"(n), "D"(a1), "S"(a2)
        : "rcx", "r11", "memory"
    );
    return ret;
}

static inline long crab_syscall3(long n, long a1, long a2, long a3) {
    long ret;
    __asm__ volatile(
        "syscall"
        : "=a"(ret)
        : "a"(n), "D"(a1), "S"(a2), "d"(a3)
        : "rcx", "r11", "memory"
    );
    return ret;
}

static inline long crab_syscall4(long n, long a1, long a2, long a3, long a4) {
    long ret;
    register long r10 __asm__("r10") = a4;
    __asm__ volatile(
        "syscall"
        : "=a"(ret)
        : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10)
        : "rcx", "r11", "memory"
    );
    return ret;
}

__asm__(
    ".text\n"
    ".global _start\n"
    ".type _start, @function\n"
    "_start:\n"
    "xor %rbp, %rbp\n"
    "and $-16, %rsp\n"
    "call crab_init_main\n"
    "ud2\n"
);

#elif defined(__aarch64__)

#define CRAB_SYS_read           63
#define CRAB_SYS_signalfd4      74
#define CRAB_SYS_exit_group     94
#define CRAB_SYS_rt_sigprocmask 135
#define CRAB_SYS_rt_sigpending  136
#define CRAB_SYS_wait4          260

static inline long crab_syscall1(long n, long a1) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a1;
    __asm__ volatile(
        "svc #0"
        : "+r"(x0)
        : "r"(x8)
        : "memory"
    );
    return x0;
}

static inline long crab_syscall2(long n, long a1, long a2) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a1;
    register long x1 __asm__("x1") = a2;
    __asm__ volatile(
        "svc #0"
        : "+r"(x0)
        : "r"(x8), "r"(x1)
        : "memory"
    );
    return x0;
}

static inline long crab_syscall3(long n, long a1, long a2, long a3) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a1;
    register long x1 __asm__("x1") = a2;
    register long x2 __asm__("x2") = a3;
    __asm__ volatile(
        "svc #0"
        : "+r"(x0)
        : "r"(x8), "r"(x1), "r"(x2)
        : "memory"
    );
    return x0;
}

static inline long crab_syscall4(long n, long a1, long a2, long a3, long a4) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a1;
    register long x1 __asm__("x1") = a2;
    register long x2 __asm__("x2") = a3;
    register long x3 __asm__("x3") = a4;
    __asm__ volatile(
        "svc #0"
        : "+r"(x0)
        : "r"(x8), "r"(x1), "r"(x2), "r"(x3)
        : "memory"
    );
    return x0;
}

__asm__(
    ".text\n"
    ".global _start\n"
    ".type _start, @function\n"
    "_start:\n"
    "mov x29, #0\n"
    "mov x30, #0\n"
    "bl crab_init_main\n"
    "brk #0\n"
);

#endif

__attribute__((noreturn, used))
void crab_init_main(void) {
    unsigned long long term_mask =
        (1ULL << (CRAB_SIGTERM - 1)) |
        (1ULL << (CRAB_SIGINT - 1));
    unsigned long long mask =
        (1ULL << (CRAB_SIGCHLD - 1)) | term_mask;

    if (crab_syscall4(
            CRAB_SYS_rt_sigprocmask,
            CRAB_SIG_BLOCK,
            (long)&mask,
            0,
            CRAB_SIGSET_SIZE) < 0) {
        crab_syscall1(CRAB_SYS_exit_group, 1);
    }

    long sfd = crab_syscall4(
        CRAB_SYS_signalfd4,
        -1,
        (long)&mask,
        CRAB_SIGSET_SIZE,
        CRAB_SFD_CLOEXEC
    );
    if (sfd < 0) {
        crab_syscall1(CRAB_SYS_exit_group, 1);
    }

    /* struct signalfd_siginfo is 128 bytes; ssi_signo is uint32_t at offset 0. */
    _Alignas(8) unsigned int fdsi[32];
    _Static_assert(sizeof(fdsi) == 128, "signalfd_siginfo ABI must be 128 bytes");

    for (;;) {
        int reaped = 0;
        for (; reaped < CRAB_REAP_BATCH_LIMIT; ) {
            int status;
            long pid = crab_syscall4(CRAB_SYS_wait4, -1, (long)&status, CRAB_WNOHANG, 0);
            if (pid > 0) {
                reaped++;
                continue;
            }
            if (pid == -CRAB_EINTR) {
                continue;
            }
            break;
        }
        if (reaped == CRAB_REAP_BATCH_LIMIT) {
            unsigned long long pending = 0;
            if (crab_syscall2(CRAB_SYS_rt_sigpending, (long)&pending, CRAB_SIGSET_SIZE) == 0 &&
                (pending & term_mask) != 0) {
                crab_syscall1(CRAB_SYS_exit_group, 0);
            }
            /* Keep draining remaining zombies without waiting for another SIGCHLD. */
            continue;
        }

        long n = crab_syscall3(CRAB_SYS_read, sfd, (long)fdsi, (long)sizeof(fdsi));
        if (n < 0) {
            if (n == -CRAB_EINTR || n == -CRAB_EAGAIN) {
                continue;
            }
            crab_syscall1(CRAB_SYS_exit_group, 1);
        }
        if (n == 0) {
            crab_syscall1(CRAB_SYS_exit_group, 1);
        }
        if (n >= (long)sizeof(fdsi[0])) {
            unsigned int signo = fdsi[0];
            if (signo == CRAB_SIGTERM || signo == CRAB_SIGINT) {
                crab_syscall1(CRAB_SYS_exit_group, 0);
            }
        }
    }
}

#else

/* Standard libc fallback for non-x86_64/aarch64 Linux architectures. */
#include <errno.h>
#include <signal.h>
#include <sys/signalfd.h>
#include <sys/wait.h>
#include <unistd.h>

#define CRAB_REAP_BATCH_LIMIT 64

int main(void) {
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGCHLD);
    sigaddset(&mask, SIGTERM);
    sigaddset(&mask, SIGINT);

    if (sigprocmask(SIG_BLOCK, &mask, NULL) < 0) {
        return 1;
    }

    int sfd = signalfd(-1, &mask, SFD_CLOEXEC);
    if (sfd < 0) {
        return 1;
    }

    struct signalfd_siginfo fdsi;
    for (;;) {
        int reaped = 0;
        for (; reaped < CRAB_REAP_BATCH_LIMIT; ) {
            int status = 0;
            pid_t pid = waitpid(-1, &status, WNOHANG);
            if (pid > 0) {
                reaped++;
                continue;
            }
            if (pid < 0 && errno == EINTR) {
                continue;
            }
            break;
        }
        if (reaped == CRAB_REAP_BATCH_LIMIT) {
            sigset_t pending;
            if (sigpending(&pending) == 0 &&
                (sigismember(&pending, SIGTERM) == 1 ||
                 sigismember(&pending, SIGINT) == 1)) {
                return 0;
            }
            continue;
        }

        ssize_t n = read(sfd, &fdsi, sizeof(fdsi));
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            return 1;
        }
        if (n == 0) {
            return 1;
        }
        if (n >= (ssize_t)sizeof(fdsi.ssi_signo)) {
            if (fdsi.ssi_signo == SIGTERM || fdsi.ssi_signo == SIGINT) {
                return 0;
            }
        }
    }
}

#endif
