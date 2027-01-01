#include "vfs_rw_shared.h"

#include <asm/unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PATH_LEN 128
#define FB_KIND_DIRTY_ONLY 0U
#define FB_KIND_RW_ONLY    1U
#define FB_KIND_BOTH       2U
#define IGNORED_PATH_PREFIX_MAX_LEN 256
#define IGNORED_PATH_PREFIXES_PER_SANDBOX 16

/* Process-ignore-rule limits. Mirror server.py:ProcessIgnoreRule shape:
 *   - executable_basename, executable_path_contains, ancestor_executable_basename
 *     are single strings; cmdline_contains is a list of substrings, all of
 *     which must appear in the NUL-joined cmdline.
 * Sized for the terminus tmux integration's actual rule set (≤4 rules,
 * each cmdline_contains ≤2 entries). */
#define IGNORE_RULES_PER_SANDBOX 16
#define RULE_FIELD_MAX_LEN 256
#define CMDLINE_CONTAINS_PARTS_MAX 8

struct ignore_rule {
  char executable_basename[RULE_FIELD_MAX_LEN];
  char executable_path_contains[RULE_FIELD_MAX_LEN];
  size_t cmdline_part_count;
  char cmdline_parts[CMDLINE_CONTAINS_PARTS_MAX][RULE_FIELD_MAX_LEN];
  char ancestor_executable_basename[RULE_FIELD_MAX_LEN];
};

struct fs_event {
  uint64_t cgroup_id;
  uint64_t ts_ns;
  uint32_t syscall_nr;
  uint32_t pid;
  int32_t fd;
  int32_t dirfd_primary;
  int32_t dirfd_secondary;
  uint64_t flags;
  uint32_t exec_id;
  uint32_t fb_kind;
  char path[PATH_LEN];
  char path_secondary[PATH_LEN];
};

struct registration {
  char sandbox_id[128];
  uint64_t cgroup_id;
  /* Per-sandbox path-prefix filter for fs events. Targets host-side helper
   * writes (CRIU's `dump.log` to the per-sandbox checkpoint dir, runc
   * state metadata, etc.) that get attributed to the sandbox cgroup
   * because they are written by tasks that transiently joined the
   * sandbox cgroup (CRIU parasite injected into container processes,
   * runc init helpers, etc.). Filtering here in the C helper avoids the
   * JSON serialization + Python parse + per-event sandbox_lock
   * acquisition cost that would otherwise burn through the per-worker
   * fs_monitor.sync budget — all for events that have nothing to do
   * with the sandbox's own filesystem state. */
  size_t ignored_path_prefix_count;
  char ignored_path_prefixes[IGNORED_PATH_PREFIXES_PER_SANDBOX][IGNORED_PATH_PREFIX_MAX_LEN];
  size_t ignored_path_prefix_lens[IGNORED_PATH_PREFIXES_PER_SANDBOX];
  /* Per-sandbox process-ignore-rule filter. Mirrors the fs-eligible
   * subset (scope=all) of server.py:ignore_process_rules. Events whose
   * pid identity matches any rule are dropped here so the JSON encode +
   * IPC + Python decode + sandbox_lock cost never gets paid. The Python
   * daemon still re-evaluates the same rules in `_handle_fs_event` as
   * belt-and-suspenders for any path that bypasses the helper.
   * `any_rule_needs_ancestors` is computed at push time so the per-event
   * fast path can skip the parent-chain walk when no rule needs it. */
  size_t ignore_rule_count;
  struct ignore_rule ignore_rules[IGNORE_RULES_PER_SANDBOX];
  bool any_rule_needs_ancestors;
  struct registration *next;
};

#define PENDING_SYNC_CAPACITY 1024
#define CTRL_QUEUE_INIT_CAPACITY 1024
#define CTRL_QUEUE_MAX_CAPACITY 65536

enum ctrl_req_kind {
  CTRL_REQ_CAPABILITIES = 1,
  CTRL_REQ_BEGIN_EXEC_RW = 2,
  CTRL_REQ_END_EXEC_RW = 3,
  CTRL_REQ_ABORT_SANDBOX_RW = 4,
};

struct ctrl_req {
  enum ctrl_req_kind kind;
  uint64_t req_id;
  uint32_t exec_id;
  char sandbox_id[128];
  uint64_t exec_cgroup_id;
  uint32_t root_pid;
  uint32_t rootfs_s_dev;
  uint32_t workspace_s_dev;
  uint64_t workspace_root_ino;
  uint64_t max_keys;
  char rootfs_mountpoint[PATH_MAX];
  char workspace_dir[PATH_MAX];
  char backend[32];
  bool collect;
  bool include_tmp_writes;
};

struct rw_path_entry {
  char *path;
  char *origin_path;
  uint64_t hash;
  bool existed_before;
  bool alive;
  bool read_preexisting;
  bool written_or_mutated;
  bool dir_scanned;
  bool truncated_before_read;
  struct rw_path_entry *next;
};

struct rw_neg_entry {
  char *path;
  uint64_t hash;
  bool is_neg_read;
  bool stopped_early;
  bool traversed_as_symlink;
  bool leaf_enoent;
  struct rw_neg_entry *next;
};

struct rw_inode_path {
  char *path;
  struct rw_inode_path *next;
};

struct rw_inode_entry {
  uint32_t s_dev;
  uint64_t ino;
  bool ever_seen;
  uint16_t pending_write_flags;
  uint32_t pending_write_nlink;
  struct rw_inode_path *paths;
  struct rw_inode_entry *next;
};

struct exec_rw_session {
  uint32_t exec_id;
  char sandbox_id[128];
  uint64_t exec_cgroup_id;
  uint32_t root_pid;
  uint32_t rootfs_s_dev;
  uint32_t workspace_s_dev;
  uint64_t workspace_root_ino;
  char rootfs_mountpoint[PATH_MAX];
  size_t rootfs_mountpoint_len;
  char workspace_dir[PATH_MAX];
  size_t workspace_dir_len;
  bool use_btf_vfs;
  bool include_tmp_writes;
  bool saw_symlink_mutation;
  size_t max_entries_cap;
  uint64_t raw_events;
  uint64_t uncertain_events;
  struct rw_path_entry **path_buckets;
  size_t path_bucket_cap;
  size_t path_count;
  struct rw_neg_entry **neg_buckets;
  size_t neg_bucket_cap;
  size_t neg_count;
  struct rw_inode_entry **inode_buckets;
  size_t inode_bucket_cap;
  size_t inode_count;
  struct exec_rw_session *next;
};

struct helper_state {
  int registered_cgroups_fd;
  int ignored_pids_fd;
  /* Non-BTF tracepoint_fallback map FDs in fs_monitor.bpf.o */
  int fb_active_count_fd;
  int fb_active_execs_fd;
  int fb_exec_cgroups_fd;
  int fb_exec_pids_fd;
  int fb_session_drops_fd;
  uint32_t fb_active_sessions;
  /* BTF VFS fast-path map FDs in fs_monitor_vfs.bpf.o */
  bool vfs_available;
  int vfs_active_count_fd;
  int vfs_active_execs_fd;
  int vfs_exec_cgroups_fd;
  int vfs_exec_pids_fd;
  int vfs_ignored_pids_fd;
  int vfs_session_drops_fd;
  int vfs_session_uncertain_fd;
  int vfs_session_submitted_fd;
  uint32_t vfs_active_sessions;
  /* Eventfd to wake main poll() immediately on stdin control/sync requests */
  int wakeup_efd;
  struct registration *registrations;
  struct exec_rw_session *exec_sessions;
  pthread_mutex_t lock;
  uint64_t pending_sync_ids[PENDING_SYNC_CAPACITY];
  size_t pending_sync_count;
  size_t pending_sync_overflow;
  struct ctrl_req *ctrl_queue;
  size_t ctrl_queue_cap;
  size_t ctrl_queue_head;
  size_t ctrl_queue_count;
  size_t ctrl_queue_overflow;
  /* Instrumentation: accumulated wall time (microseconds) spent inside
   * ring_buffer__poll + ring_buffer__consume between two sync_ack
   * emissions, and the number of events processed in that window. Both
   * are reset after emit_sync_ack so Python can attribute "helper CPU
   * time" and "event backlog drained" to each sync() round-trip. */
  uint64_t drain_us_since_prev_sync;
  uint64_t events_since_prev_sync;
};

static volatile sig_atomic_t stop_flag;

static void on_signal(int signo)
{
  (void)signo;
  stop_flag = 1;
}

static const char *syscall_name(uint32_t syscall_nr)
{
  switch (syscall_nr) {
    case __NR_write:
      return "write";
    case __NR_pwrite64:
      return "pwrite64";
    case __NR_writev:
      return "writev";
    case __NR_pwritev:
      return "pwritev";
    case __NR_pwritev2:
      return "pwritev2";
    case __NR_open:
      return "open";
    case __NR_openat:
      return "openat";
    case __NR_openat2:
      return "openat2";
    case __NR_creat:
      return "creat";
    case __NR_truncate:
      return "truncate";
    case __NR_ftruncate:
      return "ftruncate";
    case __NR_rename:
      return "rename";
    case __NR_renameat:
      return "renameat";
    case __NR_renameat2:
      return "renameat2";
    case __NR_unlink:
      return "unlink";
    case __NR_unlinkat:
      return "unlinkat";
    case __NR_mkdir:
      return "mkdir";
    case __NR_mkdirat:
      return "mkdirat";
    case __NR_rmdir:
      return "rmdir";
    case __NR_link:
      return "link";
    case __NR_linkat:
      return "linkat";
    case __NR_symlink:
      return "symlink";
    case __NR_symlinkat:
      return "symlinkat";
    case __NR_mknod:
      return "mknod";
    case __NR_mknodat:
      return "mknodat";
    case __NR_chmod:
      return "chmod";
    case __NR_fchmod:
      return "fchmod";
    case __NR_fchmodat:
      return "fchmodat";
    case __NR_chown:
      return "chown";
    case __NR_fchown:
      return "fchown";
    case __NR_fchownat:
      return "fchownat";
    case __NR_lchown:
      return "lchown";
    case __NR_setxattr:
      return "setxattr";
    case __NR_lsetxattr:
      return "lsetxattr";
    case __NR_fsetxattr:
      return "fsetxattr";
    case __NR_removexattr:
      return "removexattr";
    case __NR_lremovexattr:
      return "lremovexattr";
    case __NR_fremovexattr:
      return "fremovexattr";
    default:
      return "unknown";
  }
}

/* Mirror of server.py:_has_mutating_open_flags. Open-family events that
 * lack O_CREAT|O_TRUNC|O_TMPFILE cannot mutate the filesystem and must
 * not count toward filesystem_changed. Note: fs_monitor.bpf.c already
 * filters these at the kernel side via should_emit, so this branch
 * mostly serves as defense-in-depth for any open that slips through. */
static bool has_mutating_open_flags(uint64_t flags)
{
  uint64_t mask = O_CREAT | O_TRUNC;
#ifdef O_TMPFILE
  mask |= O_TMPFILE;
#endif
  return (flags & mask) != 0;
}

/* Mirror of server.py:_path_is_likely_persistent. /dev, /proc, /sys are
 * pseudo-filesystems whose mutating opens never represent real on-disk
 * state changes; they must be dropped even if fd_kind happens to look
 * "regular" (e.g. /proc/<pid>/fd/<n> targets). */
static bool path_is_likely_persistent(const char *path)
{
  if (!path || path[0] != '/')
    return false;
  if (strcmp(path, "/dev") == 0 || strcmp(path, "/proc") == 0 || strcmp(path, "/sys") == 0)
    return false;
  if (strncmp(path, "/dev/", 5) == 0)
    return false;
  if (strncmp(path, "/proc/", 6) == 0)
    return false;
  if (strncmp(path, "/sys/", 5) == 0)
    return false;
  return true;
}

static bool fd_kind_is_device_or_stream(const char *fd_kind)
{
  if (!fd_kind || fd_kind[0] == '\0')
    return false;
  return strcmp(fd_kind, "char") == 0 || strcmp(fd_kind, "block") == 0 ||
         strcmp(fd_kind, "fifo") == 0 || strcmp(fd_kind, "socket") == 0;
}

/* Mirror of server.py:_MUTATING_FD_KINDS. Empty/unresolved fd_kind maps
 * to Python's `event.fd_kind or "unknown"` fallback — kept by design so
 * a stat() race on /proc/<pid>/fd cannot drop a real write. */
static bool fd_kind_is_mutating(const char *fd_kind)
{
  if (!fd_kind || fd_kind[0] == '\0')
    return true;
  return strcmp(fd_kind, "regular") == 0 || strcmp(fd_kind, "directory") == 0 ||
         strcmp(fd_kind, "symlink") == 0 || strcmp(fd_kind, "unknown") == 0;
}

/* Mirror of server.py:_is_countable_fs_event. Returns true iff this
 * event represents a real filesystem mutation; non-countable events
 * are dropped here so they never cross IPC, never get JSON-decoded in
 * Python, and never sit in a per-sandbox worker queue waiting for
 * sandbox_lock. Pre-port, every such event was emitted and rejected
 * downstream — wasted work that bled the fs_sync budget under burst
 * workloads (apt-get, tar, build). */
static bool is_countable_fs_event(
  uint32_t syscall_nr,
  uint64_t flags,
  int32_t fd,
  const char *fd_kind,
  const char *primary_path,
  const char *secondary_path
)
{
  switch (syscall_nr) {
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
    case __NR_creat:
      if (!has_mutating_open_flags(flags))
        return false;
      /* When the absolute path is a real file, trust it over fd_kind:
       * resolve_fd_identity stat()s /proc/<pid>/fd/<fd> AFTER the
       * syscall returned and races with dup2/close/exec in the tracee.
       * `cat > file << 'EOF'` opens the real file then dup2/close/pipe-
       * reuses the slot, so the post-hoc stat sees a fifo for what was
       * actually a regular-file write. */
      if (path_is_likely_persistent(primary_path))
        return true;
      return !fd_kind_is_device_or_stream(fd_kind);
    case __NR_write:
    case __NR_pwrite64:
    case __NR_writev:
    case __NR_pwritev:
    case __NR_pwritev2:
    case __NR_ftruncate:
    case __NR_fchmod:
    case __NR_fchown:
    case __NR_fsetxattr:
    case __NR_fremovexattr:
      /* Match Python's `int(event.fd or -1) < 0` short-circuit: fd 0
       * (stdin) and missing fd both drop. Real shell-redirected fd-1/2
       * writes still pass — fd_kind disambiguates them. */
      if (fd <= 0)
        return false;
      if (primary_path && primary_path[0] != '\0' && !path_is_likely_persistent(primary_path))
        return false;
      return fd_kind_is_mutating(fd_kind);
    /* Path-based mutations: unconditional keep. */
    case __NR_truncate:
    case __NR_chmod:
    case __NR_fchmodat:
    case __NR_chown:
    case __NR_fchownat:
    case __NR_lchown:
    case __NR_setxattr:
    case __NR_lsetxattr:
    case __NR_removexattr:
    case __NR_lremovexattr:
    case __NR_mkdir:
    case __NR_mkdirat:
    case __NR_mknod:
    case __NR_mknodat:
    case __NR_unlink:
    case __NR_unlinkat:
    case __NR_rmdir:
    case __NR_rename:
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_link:
    case __NR_linkat:
    case __NR_symlink:
    case __NR_symlinkat:
      return true;
    default:
      return (primary_path && primary_path[0] != '\0') ||
             (secondary_path && secondary_path[0] != '\0');
  }
}

static int current_executable_dir(char *buffer, size_t buffer_len)
{
  ssize_t len = readlink("/proc/self/exe", buffer, buffer_len - 1);
  char *slash;

  if (len < 0)
    return -errno;
  buffer[len] = '\0';
  slash = strrchr(buffer, '/');
  if (!slash)
    return -EINVAL;
  *slash = '\0';
  return 0;
}

/* Forward declaration; defined later in file alongside other timing helpers. */
static uint64_t monotonic_us(void);
/* Forward declaration; defined later in file alongside other path helpers. */
static void strip_deleted_suffix(char *path);

/* ---- pid identity cache + rule evaluation ----------------------------
 *
 * Mirror of process_filter.py:PidIdentityCache. Without caching, every
 * fs event would issue 2 syscalls in `read_pid_identity` (readlink
 * /proc/<pid>/exe + read /proc/<pid>/cmdline) — and a parent-chain
 * walk on top of that whenever a rule needs ancestors. Under tmux pane
 * workloads the helper sees ~10–40k events/sec, almost all of them
 * concentrated on a few PIDs, so caching collapses this to one read
 * per (pid, ttl-window) pair.
 *
 * Layout: open-addressed hash table keyed by pid. Slot is rebound on
 * collision (LRU-by-recency-of-touch is overkill at this scale). TTL
 * handles PID reuse — at the 4M Linux PID space, reuse inside 5s is
 * essentially impossible on a normal system, and the worst-case cost
 * of a stale hit is one or two events going through the wrong rule
 * for a freshly-recycled PID. */

#define PID_CACHE_SLOTS 4096
#define PID_CACHE_TTL_US 5000000ULL
#define MAX_CMDLINE_PARTS 32
#define MAX_ANCESTORS 32
#define IDENTITY_FIELD_LEN 256
#define CMDLINE_BUF_LEN 4096

struct pid_identity_entry {
  uint32_t pid;
  uint64_t deadline_us;
  bool resolved;
  char executable_basename[IDENTITY_FIELD_LEN];
  char executable_path[PATH_MAX];
  size_t cmdline_count;
  char cmdline_parts[MAX_CMDLINE_PARTS][IDENTITY_FIELD_LEN];
  /* Combined cmdline buffer for substring matching: parts joined by
   * '\0'. Faster than per-part scans when cmdline_contains entries
   * have to match across the whole cmdline (Python uses the same
   * NUL-joined form). */
  size_t cmdline_buf_len;
  char cmdline_buf[CMDLINE_BUF_LEN];
  bool ancestors_filled;
  size_t ancestor_count;
  char ancestor_basenames[MAX_ANCESTORS][IDENTITY_FIELD_LEN];
};

static struct pid_identity_entry pid_cache[PID_CACHE_SLOTS];
static pthread_mutex_t pid_cache_lock = PTHREAD_MUTEX_INITIALIZER;

static const char *path_basename(const char *path)
{
  const char *slash = strrchr(path, '/');
  return slash ? slash + 1 : path;
}

/* Read /proc/<pid>/exe (real path) into `path_out` and populate the
 * basename copy in `basename_out`. Returns 0 on success, negative
 * errno on failure (process exited / permission denied / etc.). */
static int read_pid_executable(uint32_t pid, char *path_out, size_t path_out_len, char *basename_out, size_t basename_out_len)
{
  char proc_path[64];
  ssize_t len;

  snprintf(proc_path, sizeof(proc_path), "/proc/%u/exe", pid);
  len = readlink(proc_path, path_out, path_out_len - 1);
  if (len < 0)
    return -errno;
  path_out[len] = '\0';
  /* Match Python's str(Path(...).resolve(strict=True)).name semantics:
   * strip a possible trailing " (deleted)" suffix that the kernel
   * appends when the executable was unlinked while still in use. */
  strip_deleted_suffix(path_out);
  snprintf(basename_out, basename_out_len, "%s", path_basename(path_out));
  return 0;
}

/* Read /proc/<pid>/cmdline (NUL-separated) into the entry's parts +
 * the joined buffer. Returns 0 on success, negative errno on failure. */
static int read_pid_cmdline(uint32_t pid, struct pid_identity_entry *entry)
{
  char proc_path[64];
  int fd;
  ssize_t total_read = 0;

  snprintf(proc_path, sizeof(proc_path), "/proc/%u/cmdline", pid);
  fd = open(proc_path, O_RDONLY);
  if (fd < 0)
    return -errno;
  for (;;) {
    ssize_t n = read(fd, entry->cmdline_buf + total_read,
                     sizeof(entry->cmdline_buf) - 1 - (size_t)total_read);
    if (n <= 0)
      break;
    total_read += n;
    if ((size_t)total_read >= sizeof(entry->cmdline_buf) - 1)
      break;
  }
  close(fd);
  entry->cmdline_buf_len = (size_t)total_read;
  entry->cmdline_buf[total_read] = '\0';

  /* Split into parts (NUL-separated). Trailing NUL on a clean
   * cmdline produces an empty final part — skip empties. */
  entry->cmdline_count = 0;
  size_t start = 0;
  for (size_t i = 0; i <= (size_t)total_read; i++) {
    if (i == (size_t)total_read || entry->cmdline_buf[i] == '\0') {
      if (i > start) {
        size_t part_len = i - start;
        if (part_len >= IDENTITY_FIELD_LEN)
          part_len = IDENTITY_FIELD_LEN - 1;
        memcpy(entry->cmdline_parts[entry->cmdline_count], entry->cmdline_buf + start, part_len);
        entry->cmdline_parts[entry->cmdline_count][part_len] = '\0';
        if (++entry->cmdline_count >= MAX_CMDLINE_PARTS)
          break;
      }
      start = i + 1;
    }
  }
  return 0;
}

static int read_ppid(uint32_t pid)
{
  char proc_path[64];
  FILE *fp;
  char line[256];
  int ppid = -1;

  snprintf(proc_path, sizeof(proc_path), "/proc/%u/status", pid);
  fp = fopen(proc_path, "r");
  if (!fp)
    return -1;
  while (fgets(line, sizeof(line), fp)) {
    if (strncmp(line, "PPid:", 5) == 0) {
      ppid = atoi(line + 5);
      break;
    }
  }
  fclose(fp);
  return ppid;
}

/* Walk up to 32 ancestors. Mirror of process_filter.py:read_ancestor_basenames.
 * Stops at PID 1, depth cap, or visited cycle. Permission errors on a
 * single ancestor are non-fatal — keep walking, an ancestor higher up
 * may still be readable. */
static void fill_pid_ancestors(uint32_t pid, struct pid_identity_entry *entry)
{
  uint32_t visited[64];
  size_t visited_count = 0;
  int current = read_ppid(pid);

  entry->ancestor_count = 0;
  entry->ancestors_filled = true;
  for (int depth = 0; depth < 32; depth++) {
    if (current <= 1)
      break;
    bool seen = false;
    for (size_t i = 0; i < visited_count; i++) {
      if (visited[i] == (uint32_t)current) {
        seen = true;
        break;
      }
    }
    if (seen || visited_count >= sizeof(visited) / sizeof(visited[0]))
      break;
    visited[visited_count++] = (uint32_t)current;
    char path[PATH_MAX] = {};
    char basename[IDENTITY_FIELD_LEN] = {};
    if (read_pid_executable((uint32_t)current, path, sizeof(path), basename, sizeof(basename)) == 0) {
      if (entry->ancestor_count < MAX_ANCESTORS) {
        snprintf(entry->ancestor_basenames[entry->ancestor_count], IDENTITY_FIELD_LEN, "%s", basename);
        entry->ancestor_count++;
      }
    }
    int parent = read_ppid((uint32_t)current);
    if (parent < 0)
      break;
    current = parent;
  }
}

/* Look up `pid` in the cache, populating it if missing or expired.
 * If `needs_ancestors` is true and the cache hit lacks ancestors, this
 * also extends the entry with the ancestor walk (mirrors Python's
 * "two-shot" cache contract).
 *
 * Returns a pointer to the cache slot. The lock is held only across
 * the slot mutation; the returned pointer remains stable as long as
 * no other thread evicts the same slot, which is true because the
 * helper's stdout reader (where this is called) is single-threaded. */
static struct pid_identity_entry *pid_identity_cache_get(uint32_t pid, bool needs_ancestors)
{
  if (pid == 0)
    return NULL;

  struct pid_identity_entry *slot = &pid_cache[pid % PID_CACHE_SLOTS];
  uint64_t now = monotonic_us();

  pthread_mutex_lock(&pid_cache_lock);
  bool fresh = (slot->pid == pid && slot->deadline_us > now);
  if (!fresh) {
    /* Rebind the slot. Clear identity then refill below. */
    memset(slot, 0, sizeof(*slot));
    slot->pid = pid;
    slot->deadline_us = now + PID_CACHE_TTL_US;
  }
  pthread_mutex_unlock(&pid_cache_lock);

  if (!fresh) {
    bool ok = (read_pid_executable(pid, slot->executable_path, sizeof(slot->executable_path),
                                   slot->executable_basename, sizeof(slot->executable_basename)) == 0);
    int cmd_rc = read_pid_cmdline(pid, slot);
    if (cmd_rc != 0)
      slot->cmdline_count = 0;
    /* Mirror Python: identity is "resolved" if we got either an exe
     * path or a non-empty cmdline. */
    slot->resolved = ok || slot->cmdline_count > 0;
    if (!ok && slot->cmdline_count > 0) {
      /* Fallback basename from cmdline[0], like Python does. */
      snprintf(slot->executable_basename, sizeof(slot->executable_basename),
               "%s", path_basename(slot->cmdline_parts[0]));
    }
  }

  if (needs_ancestors && !slot->ancestors_filled && slot->resolved)
    fill_pid_ancestors(pid, slot);

  return slot->resolved ? slot : NULL;
}

static bool ancestor_set_contains(const struct pid_identity_entry *entry, const char *needle)
{
  for (size_t i = 0; i < entry->ancestor_count; i++) {
    if (strcmp(entry->ancestor_basenames[i], needle) == 0)
      return true;
  }
  return false;
}

/* Mirror of ProcessIgnoreRule.matches. All declared rule fields must
 * match for the rule to fire; an empty field is "no constraint". */
static bool rule_matches(const struct ignore_rule *rule, const struct pid_identity_entry *identity)
{
  if (rule->executable_basename[0] != '\0' &&
      strcmp(rule->executable_basename, identity->executable_basename) != 0)
    return false;
  if (rule->executable_path_contains[0] != '\0') {
    if (identity->executable_path[0] == '\0' ||
        strstr(identity->executable_path, rule->executable_path_contains) == NULL)
      return false;
  }
  for (size_t i = 0; i < rule->cmdline_part_count; i++) {
    /* memmem is non-portable but available on glibc. cmdline_buf is
     * NUL-separated, so a needle that spans multiple argv entries
     * (the Python form joins on '\0') still matches if we use
     * memmem rather than strstr. */
    if (memmem(identity->cmdline_buf, identity->cmdline_buf_len,
               rule->cmdline_parts[i], strlen(rule->cmdline_parts[i])) == NULL)
      return false;
  }
  if (rule->ancestor_executable_basename[0] != '\0') {
    if (!ancestor_set_contains(identity, rule->ancestor_executable_basename))
      return false;
  }
  return true;
}

/* Match `pid` against the registered fs-eligible rules for the
 * sandbox owning `cgroup_id`. Returns true iff at least one rule
 * matches — at which point the event must be dropped. Caller must NOT
 * hold state->lock; we acquire it briefly to snapshot the rule set
 * (the array is rule-set-bounded so this stays cheap). */
static bool pid_matches_sandbox_rules(struct helper_state *state, uint64_t cgroup_id, uint32_t pid)
{
  struct ignore_rule rules_snapshot[IGNORE_RULES_PER_SANDBOX];
  size_t rule_count = 0;
  bool needs_ancestors = false;

  pthread_mutex_lock(&state->lock);
  struct registration *item = state->registrations;
  while (item) {
    if (item->cgroup_id == cgroup_id) {
      rule_count = item->ignore_rule_count;
      if (rule_count > IGNORE_RULES_PER_SANDBOX)
        rule_count = IGNORE_RULES_PER_SANDBOX;
      memcpy(rules_snapshot, item->ignore_rules, rule_count * sizeof(struct ignore_rule));
      needs_ancestors = item->any_rule_needs_ancestors;
      break;
    }
    item = item->next;
  }
  pthread_mutex_unlock(&state->lock);
  if (rule_count == 0)
    return false;

  struct pid_identity_entry *identity = pid_identity_cache_get(pid, needs_ancestors);
  if (!identity)
    return false;
  for (size_t i = 0; i < rule_count; i++) {
    if (rule_matches(&rules_snapshot[i], identity))
      return true;
  }
  return false;
}

/* ---- duplicate-event coalescing ------------------------------------
 *
 * Build / tar / apt-get workloads emit dense bursts of events on the
 * same path: a single tar extract is open(O_CREAT) → write* → close →
 * open(O_TRUNC) → write* across thousands of files, with each file
 * generating tens of write events that all collapse to the SAME
 * `live_dirty_entries` row in Python (keyed by (device, inode) or
 * path). Pre-port, every duplicate paid for JSON encode + IPC + JSON
 * decode + sandbox_lock acquisition + dirty-entry update.
 *
 * Drop them at the helper. Key: (cgroup_id, syscall_nr, primary_path,
 * secondary_path), 64-bit FNV-1a hash. Open-addressed table with a
 * 50ms time window — long enough to absorb a burst, short enough that
 * sequenced operations on the same path (write → unlink → recreate)
 * still get a fresh dirty signal in <0.1s. Hash collisions could
 * cause false-positive coalesce; at 64 bits that's ~1-in-2^32 per
 * pair, which is negligible at our event scale.
 *
 * What this loses: `event_count` in the Python dirty-entry no longer
 * reflects the true number of writes — it counts emissions, not raw
 * events. This is diagnostic only; nothing in the scheduler hot path
 * depends on it. */

#define COALESCE_SLOTS 16384
#define COALESCE_WINDOW_US 50000ULL

struct coalesce_slot {
  uint64_t hash;
  uint64_t deadline_us;
};

static struct coalesce_slot coalesce_table[COALESCE_SLOTS];
static pthread_mutex_t coalesce_lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t fnv1a64_update(const void *data, size_t len, uint64_t seed)
{
  const uint8_t *p = data;
  uint64_t h = seed;
  for (size_t i = 0; i < len; i++) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

/* Returns true if this event is a recent duplicate and should be
 * dropped. Caller emits otherwise; the slot is rebound either way so
 * the next duplicate within the window collapses to this emission. */
static bool coalesce_event(
  uint64_t cgroup_id,
  uint32_t syscall_nr,
  const char *primary_path,
  const char *secondary_path
)
{
  uint64_t h = 0xcbf29ce484222325ULL;
  h = fnv1a64_update(&cgroup_id, sizeof(cgroup_id), h);
  h = fnv1a64_update(&syscall_nr, sizeof(syscall_nr), h);
  if (primary_path && primary_path[0] != '\0')
    h = fnv1a64_update(primary_path, strlen(primary_path), h);
  /* Separator byte so "ab|c" and "a|bc" can't hash-collide via
   * concatenation; FNV mixing already separates them, but the explicit
   * sentinel is cheap insurance. */
  h = fnv1a64_update("\xff", 1, h);
  if (secondary_path && secondary_path[0] != '\0')
    h = fnv1a64_update(secondary_path, strlen(secondary_path), h);

  uint64_t now = monotonic_us();
  size_t slot = (size_t)(h % COALESCE_SLOTS);
  bool drop;

  pthread_mutex_lock(&coalesce_lock);
  struct coalesce_slot *entry = &coalesce_table[slot];
  drop = (entry->hash == h && entry->deadline_us > now);
  /* Rebind regardless: a hash mismatch means a different event landed
   * on the same slot (different paths or syscalls), and we want to
   * coalesce subsequent duplicates of THIS event, not the prior one. */
  entry->hash = h;
  entry->deadline_us = now + COALESCE_WINDOW_US;
  pthread_mutex_unlock(&coalesce_lock);
  return drop;
}

static int update_registration_map(struct helper_state *state, const char *sandbox_id, uint64_t cgroup_id)
{
  struct registration *item = state->registrations;
  uint8_t present = 1;

  pthread_mutex_lock(&state->lock);
  while (item) {
    if (strcmp(item->sandbox_id, sandbox_id) == 0) {
      if (item->cgroup_id != cgroup_id)
        bpf_map_delete_elem(state->registered_cgroups_fd, &item->cgroup_id);
      item->cgroup_id = cgroup_id;
      pthread_mutex_unlock(&state->lock);
      return bpf_map_update_elem(state->registered_cgroups_fd, &cgroup_id, &present, BPF_ANY);
    }
    item = item->next;
  }

  item = calloc(1, sizeof(*item));
  if (!item) {
    pthread_mutex_unlock(&state->lock);
    return -ENOMEM;
  }
  snprintf(item->sandbox_id, sizeof(item->sandbox_id), "%s", sandbox_id);
  item->cgroup_id = cgroup_id;
  item->next = state->registrations;
  state->registrations = item;
  pthread_mutex_unlock(&state->lock);
  return bpf_map_update_elem(state->registered_cgroups_fd, &cgroup_id, &present, BPF_ANY);
}

static int remove_registration_map(struct helper_state *state, const char *sandbox_id)
{
  struct registration *item = NULL;
  struct registration *prev = NULL;
  int rc = -ENOENT;

  pthread_mutex_lock(&state->lock);
  item = state->registrations;
  while (item) {
    if (strcmp(item->sandbox_id, sandbox_id) == 0) {
      if (prev)
        prev->next = item->next;
      else
        state->registrations = item->next;
      bpf_map_delete_elem(state->registered_cgroups_fd, &item->cgroup_id);
      free(item);
      rc = 0;
      break;
    }
    prev = item;
    item = item->next;
  }
  pthread_mutex_unlock(&state->lock);
  return rc;
}

static int add_ignored_pid_map(struct helper_state *state, uint32_t pid)
{
  uint8_t present = 1;
  int rc;
  if (pid == 0)
    return -EINVAL;
  rc = bpf_map_update_elem(state->ignored_pids_fd, &pid, &present, BPF_ANY);
  if (state->vfs_available && state->vfs_ignored_pids_fd >= 0)
    bpf_map_update_elem(state->vfs_ignored_pids_fd, &pid, &present, BPF_ANY);
  return rc;
}

static int remove_ignored_pid_map(struct helper_state *state, uint32_t pid)
{
  int rc;
  if (pid == 0)
    return -EINVAL;
  rc = bpf_map_delete_elem(state->ignored_pids_fd, &pid);
  if (state->vfs_available && state->vfs_ignored_pids_fd >= 0)
    bpf_map_delete_elem(state->vfs_ignored_pids_fd, &pid);
  return rc;
}

static void signal_wakeup(struct helper_state *state)
{
  if (state->wakeup_efd >= 0) {
    uint64_t one = 1;
    ssize_t n = write(state->wakeup_efd, &one, sizeof(one));
    (void)n;
  }
}

static bool enqueue_ctrl_req(struct helper_state *state, const struct ctrl_req *req)
{
  bool ok = false;
  pthread_mutex_lock(&state->lock);
  if (state->ctrl_queue && state->ctrl_queue_count == state->ctrl_queue_cap &&
      state->ctrl_queue_cap < CTRL_QUEUE_MAX_CAPACITY) {
    size_t new_cap = state->ctrl_queue_cap * 2;
    if (new_cap > CTRL_QUEUE_MAX_CAPACITY)
      new_cap = CTRL_QUEUE_MAX_CAPACITY;
    struct ctrl_req *nq = calloc(new_cap, sizeof(*nq));
    if (nq) {
      for (size_t i = 0; i < state->ctrl_queue_count; i++) {
        nq[i] = state->ctrl_queue[(state->ctrl_queue_head + i) % state->ctrl_queue_cap];
      }
      free(state->ctrl_queue);
      state->ctrl_queue = nq;
      state->ctrl_queue_cap = new_cap;
      state->ctrl_queue_head = 0;
    }
  }
  if (state->ctrl_queue && state->ctrl_queue_count < state->ctrl_queue_cap) {
    size_t tail = (state->ctrl_queue_head + state->ctrl_queue_count) % state->ctrl_queue_cap;
    state->ctrl_queue[tail] = *req;
    state->ctrl_queue_count++;
    ok = true;
  } else {
    state->ctrl_queue_overflow++;
  }
  pthread_mutex_unlock(&state->lock);
  if (ok)
    signal_wakeup(state);
  return ok;
}

static int find_sandbox_id(struct helper_state *state, uint64_t cgroup_id, char *output, size_t output_len)
{
  struct registration *item;

  pthread_mutex_lock(&state->lock);
  item = state->registrations;
  while (item) {
    if (item->cgroup_id == cgroup_id) {
      snprintf(output, output_len, "%s", item->sandbox_id);
      pthread_mutex_unlock(&state->lock);
      return 0;
      break;
    }
    item = item->next;
  }
  pthread_mutex_unlock(&state->lock);
  return -ENOENT;
}

static struct registration *find_registration_by_id_locked(
  struct helper_state *state, const char *sandbox_id
)
{
  struct registration *item = state->registrations;
  while (item) {
    if (strcmp(item->sandbox_id, sandbox_id) == 0)
      return item;
    item = item->next;
  }
  return NULL;
}

/* Returns 1 if `path` matches any of the per-sandbox ignored prefixes
 * for the registration whose cgroup is `cgroup_id`, else 0. Caller must
 * NOT hold state->lock. */
static int path_matches_ignored_prefix(
  struct helper_state *state, uint64_t cgroup_id, const char *path
)
{
  struct registration *item;
  size_t path_len;
  int matched = 0;

  if (!path || path[0] == '\0')
    return 0;
  path_len = strlen(path);
  pthread_mutex_lock(&state->lock);
  item = state->registrations;
  while (item) {
    if (item->cgroup_id == cgroup_id) {
      for (size_t i = 0; i < item->ignored_path_prefix_count; i++) {
        size_t plen = item->ignored_path_prefix_lens[i];
        if (plen > 0 && plen <= path_len &&
            memcmp(item->ignored_path_prefixes[i], path, plen) == 0) {
          matched = 1;
          break;
        }
      }
      break;
    }
    item = item->next;
  }
  pthread_mutex_unlock(&state->lock);
  return matched;
}

static int set_ignored_path_prefixes_for_sandbox(
  struct helper_state *state,
  const char *sandbox_id,
  /* prefixes is a "prefix1\tprefix2\t...\tprefixN" string, tab-separated;
   * the daemon ships them this way to keep the JSON wire format simple
   * (no need to escape '\t' inside paths since paths can't contain it
   * naturally). */
  const char *prefixes
)
{
  struct registration *item;
  const char *cursor;
  const char *next;
  size_t count = 0;

  pthread_mutex_lock(&state->lock);
  item = find_registration_by_id_locked(state, sandbox_id);
  if (!item) {
    pthread_mutex_unlock(&state->lock);
    return -ENOENT;
  }
  cursor = prefixes;
  while (cursor && *cursor && count < IGNORED_PATH_PREFIXES_PER_SANDBOX) {
    size_t len;
    next = strchr(cursor, '\t');
    len = next ? (size_t)(next - cursor) : strlen(cursor);
    if (len == 0) {
      if (!next)
        break;
      cursor = next + 1;
      continue;
    }
    if (len >= IGNORED_PATH_PREFIX_MAX_LEN)
      len = IGNORED_PATH_PREFIX_MAX_LEN - 1;
    memcpy(item->ignored_path_prefixes[count], cursor, len);
    item->ignored_path_prefixes[count][len] = '\0';
    item->ignored_path_prefix_lens[count] = len;
    count++;
    if (!next)
      break;
    cursor = next + 1;
  }
  item->ignored_path_prefix_count = count;
  pthread_mutex_unlock(&state->lock);
  return 0;
}

static int hex_nibble(char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F')
    return 10 + (c - 'A');
  return -1;
}

static bool parse_hex4(const char *p, uint32_t *out)
{
  uint32_t val = 0;
  for (int i = 0; i < 4; i++) {
    int n = hex_nibble(p[i]);
    if (n < 0)
      return false;
    val = (val << 4) | (uint32_t)n;
  }
  *out = val;
  return true;
}

static size_t append_utf8(char *out, size_t out_pos, size_t out_cap, uint32_t cp)
{
  if (cp < 0x80) {
    if (out_pos + 1 < out_cap)
      out[out_pos++] = (char)cp;
  } else if (cp < 0x800) {
    if (out_pos + 2 < out_cap) {
      out[out_pos++] = (char)(0xC0 | (cp >> 6));
      out[out_pos++] = (char)(0x80 | (cp & 0x3F));
    }
  } else if (cp < 0x10000) {
    if (out_pos + 3 < out_cap) {
      out[out_pos++] = (char)(0xE0 | (cp >> 12));
      out[out_pos++] = (char)(0x80 | ((cp >> 6) & 0x3F));
      out[out_pos++] = (char)(0x80 | (cp & 0x3F));
    }
  } else if (cp <= 0x10FFFF) {
    if (out_pos + 4 < out_cap) {
      out[out_pos++] = (char)(0xF0 | (cp >> 18));
      out[out_pos++] = (char)(0x80 | ((cp >> 12) & 0x3F));
      out[out_pos++] = (char)(0x80 | ((cp >> 6) & 0x3F));
      out[out_pos++] = (char)(0x80 | (cp & 0x3F));
    }
  }
  return out_pos;
}

static int extract_string_field(const char *line, const char *key, char *output, size_t output_len)
{
  const char *p;
  size_t out_pos = 0;
  char pattern[64];

  if (output_len == 0)
    return -EINVAL;
  snprintf(pattern, sizeof(pattern), "\"%s\":\"", key);
  p = strstr(line, pattern);
  if (!p)
    return -ENOENT;
  p += strlen(pattern);

  while (*p && *p != '"') {
    if (*p == '\\') {
      p++;
      if (!*p)
        return -EINVAL;
      switch (*p) {
        case '"':
        case '\\':
        case '/':
          if (out_pos + 1 < output_len)
            output[out_pos++] = *p;
          p++;
          break;
        case 'b':
          if (out_pos + 1 < output_len)
            output[out_pos++] = '\b';
          p++;
          break;
        case 'f':
          if (out_pos + 1 < output_len)
            output[out_pos++] = '\f';
          p++;
          break;
        case 'n':
          if (out_pos + 1 < output_len)
            output[out_pos++] = '\n';
          p++;
          break;
        case 'r':
          if (out_pos + 1 < output_len)
            output[out_pos++] = '\r';
          p++;
          break;
        case 't':
          if (out_pos + 1 < output_len)
            output[out_pos++] = '\t';
          p++;
          break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(p + 1, &cp))
            return -EINVAL;
          p += 5;
          if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
            uint32_t low = 0;
            if (parse_hex4(p + 2, &low) && low >= 0xDC00 && low <= 0xDFFF) {
              cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
              p += 6;
            }
          }
          out_pos = append_utf8(output, out_pos, output_len, cp);
          break;
        }
        default:
          if (out_pos + 1 < output_len)
            output[out_pos++] = *p;
          p++;
          break;
      }
    } else {
      if (out_pos + 1 < output_len)
        output[out_pos++] = *p;
      p++;
    }
  }
  if (*p != '"')
    return -EINVAL;
  output[out_pos] = '\0';
  return 0;
}

static int extract_u64_field(const char *line, const char *key, uint64_t *value)
{
  const char *start;
  char pattern[64];

  snprintf(pattern, sizeof(pattern), "\"%s\":", key);
  start = strstr(line, pattern);
  if (!start)
    return -ENOENT;
  start += strlen(pattern);
  *value = strtoull(start, NULL, 10);
  return 0;
}

static void *stdin_loop(void *arg)
{
  struct helper_state *state = arg;
  char *line = NULL;
  size_t cap = 0;

  while (!stop_flag && getline(&line, &cap, stdin) != -1) {
    char op[64];
    char sandbox_id[128];
    uint64_t cgroup_id;

    if (extract_string_field(line, "op", op, sizeof(op)) != 0)
      continue;

    if (strcmp(op, "sync") == 0) {
      uint64_t sync_id = 0;
      if (extract_u64_field(line, "sync_id", &sync_id) != 0 || sync_id == 0)
        continue;
      pthread_mutex_lock(&state->lock);
      if (state->pending_sync_count < PENDING_SYNC_CAPACITY) {
        state->pending_sync_ids[state->pending_sync_count++] = sync_id;
      } else {
        state->pending_sync_overflow++;
      }
      pthread_mutex_unlock(&state->lock);
      signal_wakeup(state);
      continue;
    }

    if (strcmp(op, "capabilities") == 0) {
      struct ctrl_req req = {};
      req.kind = CTRL_REQ_CAPABILITIES;
      if (extract_u64_field(line, "req_id", &req.req_id) != 0)
        req.req_id = 0;
      enqueue_ctrl_req(state, &req);
      continue;
    }

    if (strcmp(op, "begin_exec_rw") == 0) {
      struct ctrl_req req = {};
      uint64_t v = 0;
      req.kind = CTRL_REQ_BEGIN_EXEC_RW;
      if (extract_u64_field(line, "req_id", &req.req_id) != 0)
        req.req_id = 0;
      if (extract_u64_field(line, "exec_id", &v) != 0 || v == 0)
        continue;
      req.exec_id = (uint32_t)v;
      if (extract_string_field(line, "sandbox_id", req.sandbox_id, sizeof(req.sandbox_id)) != 0)
        req.sandbox_id[0] = '\0';
      if (extract_u64_field(line, "exec_cgroup_id", &req.exec_cgroup_id) != 0)
        req.exec_cgroup_id = 0;
      if (extract_u64_field(line, "root_pid", &v) == 0)
        req.root_pid = (uint32_t)v;
      if (extract_u64_field(line, "rootfs_s_dev", &v) == 0)
        req.rootfs_s_dev = (uint32_t)v;
      if (extract_u64_field(line, "workspace_s_dev", &v) == 0)
        req.workspace_s_dev = (uint32_t)v;
      if (extract_u64_field(line, "workspace_root_ino", &v) == 0)
        req.workspace_root_ino = v;
      if (extract_u64_field(line, "max_keys", &v) == 0)
        req.max_keys = v;
      if (extract_string_field(line, "rootfs_mountpoint", req.rootfs_mountpoint, sizeof(req.rootfs_mountpoint)) != 0)
        req.rootfs_mountpoint[0] = '\0';
      if (extract_string_field(line, "workspace_dir", req.workspace_dir, sizeof(req.workspace_dir)) != 0)
        snprintf(req.workspace_dir, sizeof(req.workspace_dir), "/work");
      if (extract_string_field(line, "backend", req.backend, sizeof(req.backend)) != 0)
        snprintf(req.backend, sizeof(req.backend), "auto");
      if (extract_u64_field(line, "include_tmp_writes", &v) == 0)
        req.include_tmp_writes = (v != 0);
      enqueue_ctrl_req(state, &req);
      continue;
    }

    if (strcmp(op, "end_exec_rw") == 0) {
      struct ctrl_req req = {};
      uint64_t v = 0;
      req.kind = CTRL_REQ_END_EXEC_RW;
      if (extract_u64_field(line, "req_id", &req.req_id) != 0)
        req.req_id = 0;
      if (extract_u64_field(line, "exec_id", &v) != 0 || v == 0)
        continue;
      req.exec_id = (uint32_t)v;
      req.collect = true;
      if (extract_u64_field(line, "collect", &v) == 0)
        req.collect = (v != 0);
      enqueue_ctrl_req(state, &req);
      continue;
    }

    if (strcmp(op, "add_ignored_pid") == 0) {
      uint64_t pid = 0;
      if (extract_u64_field(line, "pid", &pid) != 0 || pid == 0)
        continue;
      if (add_ignored_pid_map(state, (uint32_t)pid) != 0)
        fprintf(stderr, "failed to add ignored pid %llu\n", (unsigned long long)pid);
      continue;
    }

    if (strcmp(op, "remove_ignored_pid") == 0) {
      uint64_t pid = 0;
      if (extract_u64_field(line, "pid", &pid) != 0 || pid == 0)
        continue;
      remove_ignored_pid_map(state, (uint32_t)pid);
      continue;
    }

    if (extract_string_field(line, "sandbox_id", sandbox_id, sizeof(sandbox_id)) != 0)
      continue;

    if (strcmp(op, "upsert_sandbox") == 0) {
      if (extract_u64_field(line, "cgroup_id", &cgroup_id) != 0)
        continue;
      if (update_registration_map(state, sandbox_id, cgroup_id) != 0)
        fprintf(stderr, "failed to upsert sandbox %s\n", sandbox_id);
      continue;
    }

    if (strcmp(op, "remove_sandbox") == 0) {
      struct ctrl_req req = {};
      remove_registration_map(state, sandbox_id);
      req.kind = CTRL_REQ_ABORT_SANDBOX_RW;
      snprintf(req.sandbox_id, sizeof(req.sandbox_id), "%s", sandbox_id);
      enqueue_ctrl_req(state, &req);
      continue;
    }

    if (strcmp(op, "set_ignored_path_prefixes") == 0) {
      char prefixes[IGNORED_PATH_PREFIX_MAX_LEN * IGNORED_PATH_PREFIXES_PER_SANDBOX];
      if (extract_string_field(line, "prefixes", prefixes, sizeof(prefixes)) != 0) {
        /* Empty value: clear the filter. */
        prefixes[0] = '\0';
      }
      if (set_ignored_path_prefixes_for_sandbox(state, sandbox_id, prefixes) != 0)
        fprintf(stderr, "failed to set path prefixes for sandbox %s\n", sandbox_id);
      continue;
    }

    if (strcmp(op, "clear_ignore_process_rules") == 0) {
      pthread_mutex_lock(&state->lock);
      struct registration *item = find_registration_by_id_locked(state, sandbox_id);
      if (item) {
        item->ignore_rule_count = 0;
        item->any_rule_needs_ancestors = false;
        memset(item->ignore_rules, 0, sizeof(item->ignore_rules));
      }
      pthread_mutex_unlock(&state->lock);
      continue;
    }

    if (strcmp(op, "add_ignore_process_rule") == 0) {
      char executable_basename[RULE_FIELD_MAX_LEN];
      char executable_path_contains[RULE_FIELD_MAX_LEN];
      char cmdline_contains[RULE_FIELD_MAX_LEN * CMDLINE_CONTAINS_PARTS_MAX];
      char ancestor_basename[RULE_FIELD_MAX_LEN];
      if (extract_string_field(line, "executable_basename", executable_basename, sizeof(executable_basename)) != 0)
        executable_basename[0] = '\0';
      if (extract_string_field(line, "executable_path_contains", executable_path_contains, sizeof(executable_path_contains)) != 0)
        executable_path_contains[0] = '\0';
      if (extract_string_field(line, "cmdline_contains", cmdline_contains, sizeof(cmdline_contains)) != 0)
        cmdline_contains[0] = '\0';
      if (extract_string_field(line, "ancestor_executable_basename", ancestor_basename, sizeof(ancestor_basename)) != 0)
        ancestor_basename[0] = '\0';

      pthread_mutex_lock(&state->lock);
      struct registration *item = find_registration_by_id_locked(state, sandbox_id);
      if (item && item->ignore_rule_count < IGNORE_RULES_PER_SANDBOX) {
        struct ignore_rule *rule = &item->ignore_rules[item->ignore_rule_count];
        snprintf(rule->executable_basename, RULE_FIELD_MAX_LEN, "%s", executable_basename);
        snprintf(rule->executable_path_contains, RULE_FIELD_MAX_LEN, "%s", executable_path_contains);
        snprintf(rule->ancestor_executable_basename, RULE_FIELD_MAX_LEN, "%s", ancestor_basename);
        /* Split cmdline_contains on '|'. The wire encoding uses '|'
         * because tab gets passed-through cleanly by the JSON line
         * encoder, but '|' is more visually obvious in the helper
         * stderr if logging is ever added. cmdline_contains entries
         * for the terminus rule set are short literal substrings
         * ("server-1", "session-name") so '|' is safe. */
        rule->cmdline_part_count = 0;
        const char *cursor = cmdline_contains;
        while (cursor && *cursor && rule->cmdline_part_count < CMDLINE_CONTAINS_PARTS_MAX) {
          const char *next = strchr(cursor, '|');
          size_t len = next ? (size_t)(next - cursor) : strlen(cursor);
          if (len > 0) {
            if (len >= RULE_FIELD_MAX_LEN)
              len = RULE_FIELD_MAX_LEN - 1;
            memcpy(rule->cmdline_parts[rule->cmdline_part_count], cursor, len);
            rule->cmdline_parts[rule->cmdline_part_count][len] = '\0';
            rule->cmdline_part_count++;
          }
          if (!next)
            break;
          cursor = next + 1;
        }
        item->ignore_rule_count++;
        if (rule->ancestor_executable_basename[0] != '\0')
          item->any_rule_needs_ancestors = true;
      }
      pthread_mutex_unlock(&state->lock);
      continue;
    }
  }

  free(line);
  stop_flag = 1;
  signal_wakeup(state);
  return NULL;
}

static void format_now_iso8601(char *buffer, size_t buffer_len)
{
  struct timespec ts;
  struct tm tm;

  clock_gettime(CLOCK_REALTIME, &ts);
  gmtime_r(&ts.tv_sec, &tm);
  snprintf(
    buffer,
    buffer_len,
    "%04d-%02d-%02dT%02d:%02d:%02d.%03ld+00:00",
    tm.tm_year + 1900,
    tm.tm_mon + 1,
    tm.tm_mday,
    tm.tm_hour,
    tm.tm_min,
    tm.tm_sec,
    ts.tv_nsec / 1000000L
  );
}

static void json_print_string_or_null(const char *value)
{
  const unsigned char *cursor = (const unsigned char *)value;

  if (!value || value[0] == '\0') {
    fputs("null", stdout);
    return;
  }

  fputc('"', stdout);
  while (*cursor) {
    switch (*cursor) {
      case '\\':
        fputs("\\\\", stdout);
        break;
      case '"':
        fputs("\\\"", stdout);
        break;
      case '\n':
        fputs("\\n", stdout);
        break;
      case '\r':
        fputs("\\r", stdout);
        break;
      case '\t':
        fputs("\\t", stdout);
        break;
      default:
        if (*cursor < 0x20)
          fprintf(stdout, "\\u%04x", (unsigned int)*cursor);
        else
          fputc(*cursor, stdout);
        break;
    }
    cursor++;
  }
  fputc('"', stdout);
}

static void strip_deleted_suffix(char *path)
{
  static const char suffix[] = " (deleted)";
  const size_t suffix_len = sizeof(suffix) - 1;
  size_t len = strlen(path);

  if (len >= suffix_len && strcmp(path + len - suffix_len, suffix) == 0)
    path[len - suffix_len] = '\0';
}

static int read_proc_link(const char *path, char *output, size_t output_len)
{
  ssize_t len = readlink(path, output, output_len - 1);
  if (len < 0)
    return -errno;
  output[len] = '\0';
  strip_deleted_suffix(output);
  return 0;
}

static int resolve_base_path(uint32_t pid, int32_t dirfd, char *output, size_t output_len)
{
  char proc_path[128];

  if (pid == 0)
    return -ENOENT;
  if (dirfd == AT_FDCWD)
    snprintf(proc_path, sizeof(proc_path), "/proc/%u/cwd", pid);
  else if (dirfd >= 0)
    snprintf(proc_path, sizeof(proc_path), "/proc/%u/fd/%d", pid, dirfd);
  else
    return -ENOENT;
  return read_proc_link(proc_path, output, output_len);
}

static void join_paths(char *output, size_t output_len, const char *base, const char *suffix)
{
  size_t base_len;
  size_t suffix_len;
  size_t pos = 0;

  if (output_len == 0)
    return;
  if (!suffix || suffix[0] == '\0') {
    output[0] = '\0';
    return;
  }
  if (suffix[0] == '/') {
    snprintf(output, output_len, "%s", suffix);
    return;
  }
  if (!base || base[0] == '\0') {
    snprintf(output, output_len, "%s", suffix);
    return;
  }
  base_len = strlen(base);
  if (base_len >= output_len - 1)
    base_len = output_len - 1;
  memcpy(output, base, base_len);
  pos = base_len;
  if (pos < output_len - 1) {
    output[pos++] = '/';
  }
  suffix_len = strlen(suffix);
  if (suffix_len >= output_len - pos)
    suffix_len = output_len - pos - 1;
  if (suffix_len > 0) {
    memcpy(output + pos, suffix, suffix_len);
    pos += suffix_len;
  }
  output[pos] = '\0';
}

static void resolve_event_path(
  uint32_t pid,
  int32_t dirfd,
  const char *raw_path,
  char *output,
  size_t output_len
)
{
  char base[PATH_MAX];

  output[0] = '\0';
  if (!raw_path || raw_path[0] == '\0')
    return;
  if (raw_path[0] == '/') {
    snprintf(output, output_len, "%s", raw_path);
    return;
  }
  if (resolve_base_path(pid, dirfd, base, sizeof(base)) == 0) {
    join_paths(output, output_len, base, raw_path);
    return;
  }
  snprintf(output, output_len, "%s", raw_path);
}

static void fd_kind_from_mode(mode_t mode, char *fd_kind, size_t fd_kind_len)
{
  if (S_ISREG(mode))
    snprintf(fd_kind, fd_kind_len, "regular");
  else if (S_ISDIR(mode))
    snprintf(fd_kind, fd_kind_len, "directory");
  else if (S_ISLNK(mode))
    snprintf(fd_kind, fd_kind_len, "symlink");
  else if (S_ISCHR(mode))
    snprintf(fd_kind, fd_kind_len, "char");
  else if (S_ISBLK(mode))
    snprintf(fd_kind, fd_kind_len, "block");
  else if (S_ISFIFO(mode))
    snprintf(fd_kind, fd_kind_len, "fifo");
  else if (S_ISSOCK(mode))
    snprintf(fd_kind, fd_kind_len, "socket");
}

static int resolve_fd_identity(
  uint32_t pid,
  int32_t fd,
  char *path_output,
  size_t path_output_len,
  char *fd_kind,
  size_t fd_kind_len,
  struct stat *st
)
{
  char fd_path[128];

  if (pid == 0 || fd < 0)
    return -ENOENT;
  snprintf(fd_path, sizeof(fd_path), "/proc/%u/fd/%d", pid, fd);
  if (read_proc_link(fd_path, path_output, path_output_len) != 0)
    path_output[0] = '\0';
  if (stat(fd_path, st) != 0)
    return -errno;
  fd_kind_from_mode(st->st_mode, fd_kind, fd_kind_len);
  return 0;
}

static int resolve_path_identity(const char *path, struct stat *st)
{
  if (!path || path[0] == '\0')
    return -ENOENT;
  if (lstat(path, st) != 0)
    return -errno;
  return 0;
}

/* ---- per-exec VFS RW / DirScan Net-Effect session engine -------------- */

#define RW_INIT_BUCKETS 256

static uint64_t hash_str_fnv1a(const char *s)
{
  uint64_t h = 0xcbf29ce484222325ULL;
  const unsigned char *p = (const unsigned char *)s;
  while (*p) {
    h ^= (uint64_t)(*p++);
    h *= 0x100000001b3ULL;
  }
  return h;
}

static uint64_t hash_dev_ino(uint32_t s_dev, uint64_t ino)
{
  uint64_t h = 0xcbf29ce484222325ULL;
  h ^= (uint64_t)s_dev;
  h *= 0x100000001b3ULL;
  h ^= ino;
  h *= 0x100000001b3ULL;
  return h;
}

static bool is_system_readonly_noise_path(const char *path)
{
  if (!path || path[0] != '/')
    return true;
  if (strncmp(path, "/usr/", 5) == 0 ||
      strncmp(path, "/lib/", 5) == 0 ||
      strncmp(path, "/lib64/", 7) == 0 ||
      strncmp(path, "/lib32/", 7) == 0 ||
      strncmp(path, "/bin/", 5) == 0 ||
      strncmp(path, "/sbin/", 6) == 0 ||
      strncmp(path, "/proc/", 6) == 0 ||
      strncmp(path, "/sys/", 5) == 0 ||
      strncmp(path, "/dev/", 5) == 0 ||
      strcmp(path, "/etc/ld.so.cache") == 0 ||
      strcmp(path, "/etc/ld.so.preload") == 0) {
    return true;
  }
  return false;
}

static bool path_is_inside_workspace(const struct exec_rw_session *sess, const char *path)
{
  if (!path || path[0] != '/')
    return false;
  if (sess->workspace_dir_len <= 1) /* "/" */
    return true;
  if (strncmp(path, sess->workspace_dir, sess->workspace_dir_len) != 0)
    return false;
  return path[sess->workspace_dir_len] == '\0' || path[sess->workspace_dir_len] == '/';
}

static void normalize_session_path_ex(
  const struct exec_rw_session *sess,
  const char *raw,
  bool strip_deleted,
  char *out,
  size_t out_len
)
{
  size_t len;
  const char *src = raw;

  if (out_len == 0)
    return;
  out[0] = '\0';
  if (!raw || raw[0] == '\0')
    return;

  if (sess->rootfs_mountpoint_len > 0 &&
      strncmp(raw, sess->rootfs_mountpoint, sess->rootfs_mountpoint_len) == 0) {
    char next = raw[sess->rootfs_mountpoint_len];
    if (next == '\0') {
      snprintf(out, out_len, "/");
      return;
    }
    if (next == '/') {
      src = raw + sess->rootfs_mountpoint_len;
    }
  }

  snprintf(out, out_len, "%s", src);
  if (strip_deleted)
    strip_deleted_suffix(out);
  len = strlen(out);
  while (len > 1 && out[len - 1] == '/') {
    out[--len] = '\0';
  }
}

static void normalize_session_path(
  const struct exec_rw_session *sess,
  const char *raw,
  char *out,
  size_t out_len
)
{
  normalize_session_path_ex(sess, raw, true, out, out_len);
}

static void normalize_session_path_flags(
  const struct exec_rw_session *sess,
  const char *raw,
  uint16_t ev_flags,
  char *out,
  size_t out_len
)
{
  char joined[PATH_MAX];
  bool strip_deleted = ((ev_flags & VFS_FL_UNHASHED) != 0);
  if ((ev_flags & VFS_FL_WORKSPACE_REL) != 0 && raw && raw[0] == '/') {
    if (strcmp(raw, "/") == 0) {
      snprintf(joined, sizeof(joined), "%s", sess->workspace_dir);
    } else if (sess->workspace_dir_len <= 1) {
      snprintf(joined, sizeof(joined), "%s", raw);
    } else {
      snprintf(joined, sizeof(joined), "%s%s", sess->workspace_dir, raw);
    }
    normalize_session_path_ex(sess, joined, strip_deleted, out, out_len);
    return;
  }
  normalize_session_path_ex(sess, raw, strip_deleted, out, out_len);
}

static struct exec_rw_session *find_exec_session(struct helper_state *state, uint32_t exec_id)
{
  struct exec_rw_session *s = state->exec_sessions;
  while (s) {
    if (s->exec_id == exec_id)
      return s;
    s = s->next;
  }
  return NULL;
}

static void free_inode_paths(struct rw_inode_path *p)
{
  while (p) {
    struct rw_inode_path *next = p->next;
    free(p->path);
    free(p);
    p = next;
  }
}

static void free_exec_session(struct exec_rw_session *s)
{
  if (!s)
    return;
  if (s->path_buckets) {
    for (size_t i = 0; i < s->path_bucket_cap; i++) {
      struct rw_path_entry *e = s->path_buckets[i];
      while (e) {
        struct rw_path_entry *next = e->next;
        free(e->path);
        free(e->origin_path);
        free(e);
        e = next;
      }
    }
    free(s->path_buckets);
  }
  if (s->neg_buckets) {
    for (size_t i = 0; i < s->neg_bucket_cap; i++) {
      struct rw_neg_entry *e = s->neg_buckets[i];
      while (e) {
        struct rw_neg_entry *next = e->next;
        free(e->path);
        free(e);
        e = next;
      }
    }
    free(s->neg_buckets);
  }
  if (s->inode_buckets) {
    for (size_t i = 0; i < s->inode_bucket_cap; i++) {
      struct rw_inode_entry *e = s->inode_buckets[i];
      while (e) {
        struct rw_inode_entry *next = e->next;
        free_inode_paths(e->paths);
        free(e);
        e = next;
      }
    }
    free(s->inode_buckets);
  }
  free(s);
}

static void rw_session_rehash_paths(struct exec_rw_session *s)
{
  if (s->path_bucket_cap == 0 || s->path_bucket_cap > (SIZE_MAX / 2) / sizeof(struct rw_path_entry *)) {
    s->uncertain_events++;
    return;
  }
  size_t new_cap = s->path_bucket_cap * 2;
  struct rw_path_entry **nb = calloc(new_cap, sizeof(*nb));
  if (!nb) {
    s->uncertain_events++;
    return;
  }
  for (size_t i = 0; i < s->path_bucket_cap; i++) {
    struct rw_path_entry *e = s->path_buckets[i];
    while (e) {
      struct rw_path_entry *next = e->next;
      size_t idx = (size_t)(e->hash & (new_cap - 1));
      e->next = nb[idx];
      nb[idx] = e;
      e = next;
    }
  }
  free(s->path_buckets);
  s->path_buckets = nb;
  s->path_bucket_cap = new_cap;
}

static void rw_session_rehash_inodes(struct exec_rw_session *s)
{
  if (s->inode_bucket_cap == 0 || s->inode_bucket_cap > (SIZE_MAX / 2) / sizeof(struct rw_inode_entry *)) {
    s->uncertain_events++;
    return;
  }
  size_t new_cap = s->inode_bucket_cap * 2;
  struct rw_inode_entry **nb = calloc(new_cap, sizeof(*nb));
  if (!nb) {
    s->uncertain_events++;
    return;
  }
  for (size_t i = 0; i < s->inode_bucket_cap; i++) {
    struct rw_inode_entry *e = s->inode_buckets[i];
    while (e) {
      struct rw_inode_entry *next = e->next;
      size_t idx = (size_t)(hash_dev_ino(e->s_dev, e->ino) & (new_cap - 1));
      e->next = nb[idx];
      nb[idx] = e;
      e = next;
    }
  }
  free(s->inode_buckets);
  s->inode_buckets = nb;
  s->inode_bucket_cap = new_cap;
}

static bool posix_collapse_dots(const char *in, char *out, size_t out_len)
{
  const char *seg_ptr[256];
  size_t seg_len[256];
  size_t depth = 0;
  const char *p = in;
  size_t pos = 0;

  if (out_len < 2) {
    if (out_len == 1)
      out[0] = '\0';
    return false;
  }
  if (!in || in[0] != '/') {
    out[0] = '\0';
    return false;
  }

  while (*p != '\0') {
    while (*p == '/')
      p++;
    if (*p == '\0')
      break;
    const char *start = p;
    while (*p != '\0' && *p != '/')
      p++;
    size_t len = (size_t)(p - start);
    if (len == 1 && start[0] == '.') {
      continue;
    }
    if (len == 2 && start[0] == '.' && start[1] == '.') {
      if (depth > 0)
        depth--;
      continue;
    }
    if (depth >= 256)
      return false;
    seg_ptr[depth] = start;
    seg_len[depth] = len;
    depth++;
  }

  if (depth == 0) {
    out[0] = '/';
    out[1] = '\0';
    return true;
  }

  for (size_t i = 0; i < depth; i++) {
    if (pos + 1 + seg_len[i] >= out_len)
      return false;
    out[pos++] = '/';
    memcpy(out + pos, seg_ptr[i], seg_len[i]);
    pos += seg_len[i];
  }
  out[pos] = '\0';
  return true;
}

static void rw_session_rehash_negs(struct exec_rw_session *s)
{
  if (s->neg_bucket_cap == 0 || s->neg_bucket_cap > (SIZE_MAX / 2) / sizeof(struct rw_neg_entry *)) {
    s->uncertain_events++;
    return;
  }
  size_t new_cap = s->neg_bucket_cap * 2;
  struct rw_neg_entry **nb = calloc(new_cap, sizeof(*nb));
  if (!nb) {
    s->uncertain_events++;
    return;
  }
  for (size_t i = 0; i < s->neg_bucket_cap; i++) {
    struct rw_neg_entry *e = s->neg_buckets[i];
    while (e) {
      struct rw_neg_entry *next = e->next;
      size_t idx = (size_t)(e->hash & (new_cap - 1));
      e->next = nb[idx];
      nb[idx] = e;
      e = next;
    }
  }
  free(s->neg_buckets);
  s->neg_buckets = nb;
  s->neg_bucket_cap = new_cap;
}

static struct rw_neg_entry *rw_session_find_neg(
  const struct exec_rw_session *s,
  const char *path
)
{
  uint64_t h;
  size_t idx;
  struct rw_neg_entry *e;

  if (!path || path[0] != '/' || !s->neg_buckets)
    return NULL;
  h = hash_str_fnv1a(path);
  idx = (size_t)(h & (s->neg_bucket_cap - 1));
  e = s->neg_buckets[idx];
  while (e) {
    if (e->hash == h && strcmp(e->path, path) == 0)
      return e;
    e = e->next;
  }
  return NULL;
}

static struct rw_path_entry *rw_session_find_path(
  const struct exec_rw_session *s,
  const char *path
);

static struct rw_path_entry *rw_session_get_or_create_path(
  struct exec_rw_session *s,
  const char *path,
  bool default_existed_before
);

static void rw_mark_origin_read(struct exec_rw_session *s, struct rw_path_entry *e);

static struct rw_neg_entry *rw_session_get_or_create_neg(
  struct exec_rw_session *s,
  const char *path
)
{
  uint64_t h;
  size_t idx;
  struct rw_neg_entry *e;

  if (!path || path[0] != '/' || !s->neg_buckets)
    return NULL;
  if (s->neg_count >= (s->neg_bucket_cap / 10) * 7)
    rw_session_rehash_negs(s);

  h = hash_str_fnv1a(path);
  idx = (size_t)(h & (s->neg_bucket_cap - 1));
  e = s->neg_buckets[idx];
  while (e) {
    if (e->hash == h && strcmp(e->path, path) == 0)
      return e;
    e = e->next;
  }

  if (s->max_entries_cap > 0 && s->neg_count >= s->max_entries_cap) {
    s->uncertain_events++;
    return NULL;
  }

  e = calloc(1, sizeof(*e));
  if (!e) {
    s->uncertain_events++;
    return NULL;
  }
  e->path = strdup(path);
  if (!e->path) {
    free(e);
    s->uncertain_events++;
    return NULL;
  }
  e->hash = h;
  e->next = s->neg_buckets[idx];
  s->neg_buckets[idx] = e;
  s->neg_count++;
  return e;
}

static void rw_mark_neg_meta(
  struct exec_rw_session *s,
  const char *path,
  bool stopped_early,
  bool traversed_as_symlink,
  bool leaf_enoent
)
{
  struct rw_neg_entry *e = rw_session_get_or_create_neg(s, path);
  if (!e)
    return;
  if (stopped_early)
    e->stopped_early = true;
  if (traversed_as_symlink)
    e->traversed_as_symlink = true;
  if (leaf_enoent)
    e->leaf_enoent = true;
}

static void rw_record_neg_lookup_path(
  struct exec_rw_session *s,
  const char *candidate,
  bool stopped_early
);

static void rw_record_eexist_read_path(struct exec_rw_session *s, const char *candidate)
{
  struct rw_path_entry *e;
  if (!candidate || candidate[0] != '/')
    return;
  if (!path_is_inside_workspace(s, candidate))
    return;
  if (s->workspace_dir_len > 1 && strcmp(candidate, s->workspace_dir) == 0)
    return;
  if (s->workspace_dir_len <= 1 && is_system_readonly_noise_path(candidate))
    return;
  e = rw_session_get_or_create_path(s, candidate, true);
  rw_mark_origin_read(s, e);
}

/* Resolve a container-relative/absolute lookup (-ENOENT or -EEXIST) left-to-right
 * under rootfs_mountpoint, following POSIX/Linux link_path_walk() semantics:
 * symlinks are expanded BEFORE any following "..", and traversal stops at the
 * first ENOENT component rather than lexically collapsing past a missing
 * directory. Any ambiguous case (symlink mutation TOCTOU, alive-entry vanished
 * before drain, hop cap > 40, bind-mounted workspace with a distinct s_dev,
 * missing rootfs_mountpoint, or unexpected host lstat/readlink error)
 * conservatively flags uncertainty. */
static void resolve_and_record_neg_lookup(
  struct exec_rw_session *s,
  const char *raw_joined,
  bool is_eexist
)
{
  char cur[PATH_MAX];
  char rem[PATH_MAX];
  char next_cur[PATH_MAX];
  char host_path[PATH_MAX];
  char link_buf[PATH_MAX];
  char new_rem[PATH_MAX];
  size_t cur_len = 1;
  int hops = 0;
  bool bind_mounted_ws;

  if (!raw_joined || raw_joined[0] != '/')
    return;

  bind_mounted_ws = (s->workspace_s_dev != 0 && s->rootfs_s_dev != 0 &&
                     s->workspace_s_dev != s->rootfs_s_dev);
  if (s->rootfs_mountpoint_len == 0) {
    /* Cannot safely walk container symlinks from the host when rootfs is unknown. */
    char lex_norm[PATH_MAX];
    if (!posix_collapse_dots(raw_joined, lex_norm, sizeof(lex_norm))) {
      s->uncertain_events++;
      return;
    }
    if (path_is_inside_workspace(s, lex_norm) || strstr(raw_joined, "..") != NULL)
      s->uncertain_events++;
    if (is_eexist)
      rw_record_eexist_read_path(s, lex_norm);
    else
      rw_record_neg_lookup_path(s, lex_norm, false);
    return;
  }

  cur[0] = '/';
  cur[1] = '\0';

  const char *src = raw_joined;
  while (*src == '/')
    src++;
  if (strlen(src) >= sizeof(rem)) {
    s->uncertain_events++;
    return;
  }
  strcpy(rem, src);

  while (rem[0] != '\0') {
    char *p = rem;
    while (*p == '/')
      p++;
    if (*p == '\0')
      break;
    char *slash = strchr(p, '/');
    size_t comp_len = slash ? (size_t)(slash - p) : strlen(p);
    char *rest = slash ? slash + 1 : p + comp_len;
    while (*rest == '/')
      rest++;

    if (comp_len == 1 && p[0] == '.') {
      memmove(rem, rest, strlen(rest) + 1);
      continue;
    }
    if (comp_len == 2 && p[0] == '.' && p[1] == '.') {
      if (cur_len > 1) {
        char *last_slash = strrchr(cur, '/');
        if (last_slash && last_slash != cur) {
          cur_len = (size_t)(last_slash - cur);
        } else {
          cur_len = 1;
        }
        cur[cur_len] = '\0';
      }
      memmove(rem, rest, strlen(rest) + 1);
      continue;
    }

    size_t next_len;
    if (cur_len == 1) {
      if (1 + comp_len >= sizeof(next_cur)) {
        s->uncertain_events++;
        return;
      }
      next_cur[0] = '/';
      memcpy(next_cur + 1, p, comp_len);
      next_len = 1 + comp_len;
      next_cur[next_len] = '\0';
    } else {
      if (cur_len + 1 + comp_len >= sizeof(next_cur)) {
        s->uncertain_events++;
        return;
      }
      memcpy(next_cur, cur, cur_len);
      next_cur[cur_len] = '/';
      memcpy(next_cur + cur_len + 1, p, comp_len);
      next_len = cur_len + 1 + comp_len;
      next_cur[next_len] = '\0';
    }

    /* When workspace_dir is bind-mounted on a separate device, host rootfs
     * traversal cannot see inside workspace_dir (even via /usr/bridge -> /work);
     * downgrade as soon as the walk reaches workspace_dir. */
    if (bind_mounted_ws && path_is_inside_workspace(s, next_cur)) {
      s->uncertain_events++;
      return;
    }

    if (s->rootfs_mountpoint_len + next_len >= sizeof(host_path)) {
      s->uncertain_events++;
      return;
    }
    memcpy(host_path, s->rootfs_mountpoint, s->rootfs_mountpoint_len);
    memcpy(host_path + s->rootfs_mountpoint_len, next_cur, next_len + 1);

    struct stat st;
    if (lstat(host_path, &st) != 0) {
      int err = errno;
      if (err == ENOENT) {
        if (is_eexist) {
          /* Path existed at O_CREAT|O_EXCL time but vanished before drain. */
          s->uncertain_events++;
          return;
        }
        bool has_rest = (rest[0] != '\0');
        struct rw_path_entry *pe = rw_session_find_path(s, next_cur);
        /* If this session already observed next_cur alive (e.g. a dangling
         * symlink followed during this lookup and then unlinked before drain),
         * host lstat sees ENOENT too early and cannot read its target. */
        if (pe != NULL && pe->alive) {
          s->uncertain_events++;
          return;
        }
        if (has_rest && (s->saw_symlink_mutation || pe != NULL)) {
          s->uncertain_events++;
          return;
        }
        if (has_rest) {
          rw_mark_neg_meta(s, next_cur, true, false, false);
        } else {
          rw_mark_neg_meta(s, next_cur, false, false, true);
        }
        rw_record_neg_lookup_path(s, next_cur, has_rest);
        return;
      }
      s->uncertain_events++;
      return;
    }

    if (S_ISLNK(st.st_mode)) {
      /* Record every traversed symlink (including under /tmp or /usr) so any
       * later unlink/rename/symlink replacement before drain flags uncertainty. */
      rw_mark_neg_meta(s, next_cur, false, true, false);
      /* O_CREAT|O_EXCL on an existing leaf symlink returns -EEXIST without
       * following the final symlink; record the symlink itself as read. */
      if (is_eexist && rest[0] == '\0') {
        rw_record_eexist_read_path(s, next_cur);
        return;
      }
      if (s->saw_symlink_mutation) {
        s->uncertain_events++;
        return;
      }
      if (++hops > 40) {
        s->uncertain_events++;
        return;
      }
      ssize_t rlen = readlink(host_path, link_buf, sizeof(link_buf) - 1);
      if (rlen <= 0 || (size_t)rlen >= sizeof(link_buf) - 1) {
        s->uncertain_events++;
        return;
      }
      link_buf[rlen] = '\0';
      const char *target = link_buf;
      if (target[0] == '/') {
        cur[0] = '/';
        cur[1] = '\0';
        cur_len = 1;
        while (*target == '/')
          target++;
      }
      size_t tlen = strlen(target);
      size_t r_rem_len = strlen(rest);
      if (r_rem_len > 0) {
        if (tlen + 1 + r_rem_len >= sizeof(new_rem)) {
          s->uncertain_events++;
          return;
        }
        memcpy(new_rem, target, tlen);
        new_rem[tlen] = '/';
        memcpy(new_rem + tlen + 1, rest, r_rem_len + 1);
      } else {
        if (tlen >= sizeof(new_rem)) {
          s->uncertain_events++;
          return;
        }
        memcpy(new_rem, target, tlen + 1);
      }
      strcpy(rem, new_rem);
      continue;
    }

    memcpy(cur, next_cur, next_len + 1);
    cur_len = next_len;
    if (rest[0] != '\0' && !S_ISDIR(st.st_mode)) {
      s->uncertain_events++;
      return;
    }
    memmove(rem, rest, strlen(rest) + 1);
  }

  /* All components exist on the host: for -EEXIST record a positive read of
   * the existing path; for -ENOENT (created shortly after lookup before drain)
   * record the final resolved path as a pre-exec negative read. */
  if (is_eexist)
    rw_record_eexist_read_path(s, cur);
  else
    rw_record_neg_lookup_path(s, cur, false);
}

static struct rw_path_entry *rw_session_find_path(
  const struct exec_rw_session *s,
  const char *path
)
{
  uint64_t h;
  size_t idx;
  struct rw_path_entry *e;

  if (!path || path[0] != '/' || !s->path_buckets)
    return NULL;
  h = hash_str_fnv1a(path);
  idx = (size_t)(h & (s->path_bucket_cap - 1));
  e = s->path_buckets[idx];
  while (e) {
    if (e->hash == h && strcmp(e->path, path) == 0)
      return e;
    e = e->next;
  }
  return NULL;
}

static struct rw_path_entry *rw_session_get_or_create_path(
  struct exec_rw_session *s,
  const char *path,
  bool default_existed_before
)
{
  uint64_t h;
  size_t idx;
  struct rw_path_entry *e;

  if (!path || path[0] != '/')
    return NULL;
  if (s->path_count >= (s->path_bucket_cap / 10) * 7)
    rw_session_rehash_paths(s);

  h = hash_str_fnv1a(path);
  idx = (size_t)(h & (s->path_bucket_cap - 1));
  e = s->path_buckets[idx];
  while (e) {
    if (e->hash == h && strcmp(e->path, path) == 0)
      return e;
    e = e->next;
  }

  if (s->max_entries_cap > 0 && s->path_count >= s->max_entries_cap) {
    s->uncertain_events++;
    return NULL;
  }

  e = calloc(1, sizeof(*e));
  if (!e) {
    s->uncertain_events++;
    return NULL;
  }
  e->path = strdup(path);
  if (!e->path) {
    free(e);
    s->uncertain_events++;
    return NULL;
  }
  if (default_existed_before) {
    e->origin_path = strdup(path);
    if (!e->origin_path) {
      free(e->path);
      free(e);
      s->uncertain_events++;
      return NULL;
    }
  }
  e->hash = h;
  e->existed_before = default_existed_before;
  e->alive = true;
  e->next = s->path_buckets[idx];
  s->path_buckets[idx] = e;
  s->path_count++;
  return e;
}

static void rw_mark_origin_read(struct exec_rw_session *s, struct rw_path_entry *e)
{
  if (!e || !e->alive || e->truncated_before_read || !e->origin_path)
    return;
  if (strcmp(e->origin_path, e->path) == 0) {
    if (e->existed_before)
      e->read_preexisting = true;
    return;
  }
  struct rw_path_entry *orig = rw_session_get_or_create_path(s, e->origin_path, true);
  if (orig && orig->existed_before)
    orig->read_preexisting = true;
}

static void rw_apply_trunc_zero(struct rw_path_entry *e)
{
  if (!e)
    return;
  free(e->origin_path);
  e->origin_path = NULL;
  e->truncated_before_read = true;
}

static void rw_apply_write_to_path(struct exec_rw_session *s, const char *path, uint16_t ev_flags)
{
  struct rw_path_entry *e = rw_session_get_or_create_path(s, path, true);
  if (!e)
    return;
  e->alive = true;
  e->written_or_mutated = true;
  if ((ev_flags & VFS_FL_TRUNC_ZERO) != 0)
    rw_apply_trunc_zero(e);
}

static void rw_record_neg_lookup_path(
  struct exec_rw_session *s,
  const char *candidate,
  bool stopped_early
)
{
  struct rw_neg_entry *e;

  if (!candidate || candidate[0] != '/' || !s->neg_buckets)
    return;
  if (!path_is_inside_workspace(s, candidate))
    return;
  if (s->workspace_dir_len > 1 && strcmp(candidate, s->workspace_dir) == 0)
    return;
  if (s->workspace_dir_len <= 1 && is_system_readonly_noise_path(candidate))
    return;

  /* If an entry already exists in path_buckets, this path was already
   * created/unlinked/renamed or read earlier in the same exec; an -ENOENT now
   * does not observe pre-exec absence (e.g. create -> unlink -> ENOENT cancels
   * out cleanly). Never insert into path_buckets so negative lookups cannot
   * poison existed_before state for subsequent mutations. */
  if (rw_session_find_path(s, candidate) != NULL)
    return;

  e = rw_session_get_or_create_neg(s, candidate);
  if (!e)
    return;
  e->is_neg_read = true;
  if (stopped_early)
    e->stopped_early = true;
}

static size_t count_inode_paths(const struct rw_inode_entry *ie)
{
  size_t n = 0;
  if (!ie)
    return 0;
  for (struct rw_inode_path *p = ie->paths; p; p = p->next)
    n++;
  return n;
}

static void check_hardlink_uncertainty(
  struct exec_rw_session *s,
  const struct rw_inode_entry *ie,
  uint32_t nlink
)
{
  /* Any write to an inode with surviving directory entries (nlink > 0) that
   * outnumber the aliases observed by this session (including open(a)->unlink(a)->write(fd)
   * on a pre-existing hardlink where nlink drops 2->1 while paths==0) must
   * downgrade rw_sets_exact. Truly orphaned inodes (nlink == 0) stay exact. */
  if (nlink > 0 && (!ie || count_inode_paths(ie) < (size_t)nlink))
    s->uncertain_events++;
}

static struct rw_inode_entry *rw_session_find_inode(
  const struct exec_rw_session *s,
  uint32_t s_dev,
  uint64_t ino
)
{
  size_t idx;
  struct rw_inode_entry *e;

  if (ino == 0 || !s->inode_buckets)
    return NULL;
  idx = (size_t)(hash_dev_ino(s_dev, ino) & (s->inode_bucket_cap - 1));
  e = s->inode_buckets[idx];
  while (e) {
    if (e->s_dev == s_dev && e->ino == ino)
      return e;
    e = e->next;
  }
  return NULL;
}

static struct rw_inode_entry *rw_session_get_or_create_inode(
  struct exec_rw_session *s,
  uint32_t s_dev,
  uint64_t ino
)
{
  size_t idx;
  struct rw_inode_entry *e;

  if (ino == 0 || !s->inode_buckets)
    return NULL;
  if (s->inode_count >= (s->inode_bucket_cap / 10) * 7)
    rw_session_rehash_inodes(s);

  e = rw_session_find_inode(s, s_dev, ino);
  if (e)
    return e;

  if (s->max_entries_cap > 0 && s->inode_count >= s->max_entries_cap) {
    s->uncertain_events++;
    return NULL;
  }

  e = calloc(1, sizeof(*e));
  if (!e) {
    s->uncertain_events++;
    return NULL;
  }
  e->s_dev = s_dev;
  e->ino = ino;
  idx = (size_t)(hash_dev_ino(s_dev, ino) & (s->inode_bucket_cap - 1));
  e->next = s->inode_buckets[idx];
  s->inode_buckets[idx] = e;
  s->inode_count++;
  return e;
}

static void rw_session_bind_inode(
  struct exec_rw_session *s,
  uint32_t s_dev,
  uint64_t ino,
  const char *path
)
{
  struct rw_inode_entry *e;
  struct rw_inode_path *p;

  if (ino == 0 || !path || path[0] != '/')
    return;
  e = rw_session_get_or_create_inode(s, s_dev, ino);
  if (!e)
    return;
  e->ever_seen = true;

  for (p = e->paths; p; p = p->next) {
    if (strcmp(p->path, path) == 0)
      break;
  }
  if (!p) {
    p = calloc(1, sizeof(*p));
    if (!p) {
      s->uncertain_events++;
      return;
    }
    p->path = strdup(path);
    if (!p->path) {
      free(p);
      s->uncertain_events++;
      return;
    }
    p->next = e->paths;
    e->paths = p;
  }

  /* Flush any write event that raced ahead of this OPEN binding. */
  if (e->pending_write_flags != 0) {
    uint16_t pending = e->pending_write_flags;
    uint32_t pending_nlink = e->pending_write_nlink;
    e->pending_write_flags = 0;
    e->pending_write_nlink = 0;
    check_hardlink_uncertainty(s, e, pending_nlink);
    for (struct rw_inode_path *q = e->paths; q; q = q->next)
      rw_apply_write_to_path(s, q->path, pending);
  }
}

static void rw_session_unbind_inode_path(
  struct exec_rw_session *s,
  uint32_t s_dev,
  uint64_t ino,
  const char *path
)
{
  struct rw_inode_entry *e;
  struct rw_inode_path **pp;

  if (ino == 0 || !path || path[0] != '/')
    return;
  e = rw_session_get_or_create_inode(s, s_dev, ino);
  if (!e)
    return;
  e->ever_seen = true;

  pp = &e->paths;
  while (*pp) {
    if (strcmp((*pp)->path, path) == 0) {
      struct rw_inode_path *dead = *pp;
      *pp = dead->next;
      free(dead->path);
      free(dead);
      return;
    }
    pp = &(*pp)->next;
  }
}

static void rw_rewrite_dir_descendants(
  struct exec_rw_session *s,
  const char *old_dir,
  const char *new_dir
)
{
  size_t old_len = strlen(old_dir);
  size_t cap = 64;
  size_t count = 0;
  struct rw_path_entry **matches = calloc(cap, sizeof(*matches));
  if (!matches) {
    s->uncertain_events++;
    return;
  }

  for (size_t i = 0; i < s->path_bucket_cap; i++) {
    for (struct rw_path_entry *e = s->path_buckets[i]; e; e = e->next) {
      if (e->alive && strncmp(e->path, old_dir, old_len) == 0 && e->path[old_len] == '/') {
        if (count == cap) {
          size_t new_cap = cap * 2;
          struct rw_path_entry **nm = realloc(matches, new_cap * sizeof(*nm));
          if (!nm) {
            s->uncertain_events++;
            free(matches);
            return;
          }
          matches = nm;
          cap = new_cap;
        }
        matches[count++] = e;
      }
    }
  }

  for (size_t i = 0; i < count; i++) {
    struct rw_path_entry *src = matches[i];
    char dst_path[PATH_MAX];
    int n = snprintf(dst_path, sizeof(dst_path), "%s%s", new_dir, src->path + old_len);
    if (n <= 0 || (size_t)n >= sizeof(dst_path)) {
      s->uncertain_events++;
      continue;
    }
    struct rw_path_entry *dst = rw_session_get_or_create_path(s, dst_path, false);
    if (!dst)
      continue;
    char *origin = src->origin_path;
    bool trunc = src->truncated_before_read;
    src->origin_path = NULL;
    src->alive = false;
    if (!src->existed_before) {
      src->written_or_mutated = false;
      src->dir_scanned = false;
    } else {
      src->written_or_mutated = true;
    }
    dst->alive = true;
    dst->written_or_mutated = true;
    free(dst->origin_path);
    dst->origin_path = origin;
    dst->truncated_before_read = (origin == NULL) ? true : trunc;
  }
  free(matches);

  /* Also rewrite live inode-to-path bindings under old_dir/ so subsequent
   * descriptor writes (write/ftruncate) update the moved path, not old_dir/. */
  if (s->inode_buckets) {
    for (size_t i = 0; i < s->inode_bucket_cap; i++) {
      for (struct rw_inode_entry *ie = s->inode_buckets[i]; ie; ie = ie->next) {
        for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
          if (strncmp(p->path, old_dir, old_len) == 0 && p->path[old_len] == '/') {
            char dst_path[PATH_MAX];
            int n = snprintf(dst_path, sizeof(dst_path), "%s%s", new_dir, p->path + old_len);
            if (n <= 0 || (size_t)n >= sizeof(dst_path)) {
              s->uncertain_events++;
              continue;
            }
            char *dup = strdup(dst_path);
            if (dup) {
              free(p->path);
              p->path = dup;
            } else {
              s->uncertain_events++;
            }
          }
        }
      }
    }
  }
}

static void rw_apply_file_open(
  struct exec_rw_session *s,
  uint32_t s_dev,
  uint64_t ino,
  uint16_t ev_flags,
  uint32_t nlink,
  const char *raw_path
)
{
  char norm[PATH_MAX];
  bool created = (ev_flags & VFS_FL_CREATED) != 0;
  bool trunc_zero = (ev_flags & VFS_FL_TRUNC_ZERO) != 0;
  bool is_write = (ev_flags & VFS_FL_WRITE) != 0;
  bool writable_fd = (ev_flags & VFS_FL_WRITABLE_FD) != 0;
  bool is_read = (ev_flags & VFS_FL_READ) != 0;
  struct rw_path_entry *e;

  normalize_session_path_flags(s, raw_path, ev_flags, norm, sizeof(norm));
  if (norm[0] != '/')
    return;

  /* Fast-drop strictly read-only system library opens outside workspace so they
   * never allocate heap entries. Always bind writable_fd opens (including
   * O_RDWR without O_TRUNC under /usr or /lib) so subsequent writes resolve. */
  if (!is_write && !writable_fd && !path_is_inside_workspace(s, norm) && is_system_readonly_noise_path(norm))
    return;

  if (ino != 0)
    rw_session_bind_inode(s, s_dev, ino, norm);

  if (!is_write && !is_read)
    return;

  e = rw_session_get_or_create_path(s, norm, !created);
  if (!e)
    return;

  if (created) {
    e->alive = true;
    e->written_or_mutated = true;
    free(e->origin_path);
    e->origin_path = NULL;
    e->truncated_before_read = true;
  }
  if (trunc_zero) {
    e->alive = true;
    e->written_or_mutated = true;
    rw_apply_trunc_zero(e);
  }
  if (is_write) {
    e->alive = true;
    e->written_or_mutated = true;
    if (!created && ino != 0) {
      struct rw_inode_entry *ie = rw_session_find_inode(s, s_dev, ino);
      check_hardlink_uncertainty(s, ie, nlink);
      if (ie) {
        for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
          if (strcmp(p->path, norm) != 0)
            rw_apply_write_to_path(s, p->path, ev_flags);
        }
      }
    }
  }
  if (is_read) {
    rw_mark_origin_read(s, e);
  }
}

static int handle_vfs_event(void *ctx, void *data, size_t data_sz)
{
  struct helper_state *state = ctx;
  const struct vfs_rw_hdr *hdr;
  struct exec_rw_session *s;

  if (data_sz < sizeof(*hdr))
    return 0;
  hdr = data;
  s = find_exec_session(state, hdr->exec_id);
  if (!s)
    return 0;
  s->raw_events++;

  switch (hdr->ev_type) {
    case VFS_EV_FILE_OPEN: {
      const struct vfs_rw_path_event *ev;
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      rw_apply_file_open(s, hdr->s_dev, hdr->ino, hdr->ev_flags, hdr->nlink, ev->path);
      return 0;
    }
    case VFS_EV_META_READ: {
      const struct vfs_rw_path_event *ev;
      char norm[PATH_MAX];
      struct rw_path_entry *e;
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, norm, sizeof(norm));
      if (norm[0] != '/' || !path_is_inside_workspace(s, norm))
        return 0;
      if (s->workspace_dir_len > 1 && strcmp(norm, s->workspace_dir) == 0)
        return 0;
      if (s->workspace_dir_len <= 1 && is_system_readonly_noise_path(norm))
        return 0;
      e = rw_session_get_or_create_path(s, norm, true);
      rw_mark_origin_read(s, e);
      return 0;
    }
    case VFS_EV_NEG_LOOKUP: {
      const struct vfs_rw_dual_path_event *ev;
      char raw_joined[PATH_MAX];
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      if (ev->path2[0] == '\0')
        return 0;
      if (ev->path2[0] == '/') {
        /* Copy raw kernel filename verbatim so literal " (deleted)" suffixes
         * in user pathnames are never stripped like /proc/pid/fd readlinks. */
        snprintf(raw_joined, sizeof(raw_joined), "%s", ev->path2);
      } else {
        char base_norm[PATH_MAX];
        normalize_session_path_flags(s, ev->path, hdr->ev_flags, base_norm, sizeof(base_norm));
        if (base_norm[0] != '/')
          return 0;
        join_paths(raw_joined, sizeof(raw_joined), base_norm, ev->path2);
      }
      resolve_and_record_neg_lookup(s, raw_joined, (hdr->ev_flags & VFS_FL_EEXIST) != 0);
      return 0;
    }
    case VFS_EV_DIR_OPEN: {
      const struct vfs_rw_path_event *ev;
      char norm[PATH_MAX];
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, norm, sizeof(norm));
      if (norm[0] != '/')
        return 0;
      if (!path_is_inside_workspace(s, norm) && is_system_readonly_noise_path(norm))
        return 0;
      rw_session_bind_inode(s, hdr->s_dev, hdr->ino, norm);
      return 0;
    }
    case VFS_EV_DIR_SCAN: {
      struct rw_inode_entry *ie = rw_session_find_inode(s, hdr->s_dev, hdr->ino);
      if (!ie)
        return 0;
      for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
        if (!path_is_inside_workspace(s, p->path))
          continue;
        struct rw_path_entry *e = rw_session_get_or_create_path(s, p->path, true);
        if (e)
          e->dir_scanned = true;
      }
      return 0;
    }
    case VFS_EV_INODE_WRITE: {
      struct rw_inode_entry *ie = rw_session_find_inode(s, hdr->s_dev, hdr->ino);
      if (ie && ie->ever_seen) {
        check_hardlink_uncertainty(s, ie, hdr->nlink);
        for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
          rw_apply_write_to_path(s, p->path, hdr->ev_flags);
        }
        return 0;
      }
      /* Either the OPEN event raced behind this write or was missed: record it
       * as pending so OPEN can resolve it, or flag uncertainty at end_exec_rw. */
      ie = rw_session_get_or_create_inode(s, hdr->s_dev, hdr->ino);
      if (ie) {
        ie->pending_write_flags |= (hdr->ev_flags | VFS_FL_WRITE);
        if (hdr->nlink > ie->pending_write_nlink)
          ie->pending_write_nlink = hdr->nlink;
      }
      return 0;
    }
    case VFS_EV_PATH_WRITE: {
      const struct vfs_rw_path_event *ev;
      char norm[PATH_MAX];
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, norm, sizeof(norm));
      if (norm[0] != '/')
        return 0;
      if (hdr->ino != 0) {
        rw_session_bind_inode(s, hdr->s_dev, hdr->ino, norm);
        struct rw_inode_entry *ie = rw_session_find_inode(s, hdr->s_dev, hdr->ino);
        check_hardlink_uncertainty(s, ie, hdr->nlink);
        if (ie && ie->paths) {
          for (struct rw_inode_path *p = ie->paths; p; p = p->next)
            rw_apply_write_to_path(s, p->path, hdr->ev_flags);
          return 0;
        }
      }
      rw_apply_write_to_path(s, norm, hdr->ev_flags);
      return 0;
    }
    case VFS_EV_UNLINK:
    case VFS_EV_RMDIR: {
      const struct vfs_rw_path_event *ev;
      char norm[PATH_MAX];
      struct rw_path_entry *e;
      struct rw_neg_entry *neg;
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, norm, sizeof(norm));
      if (norm[0] != '/')
        return 0;
      /* If an earlier negative lookup stopped early on this path during host
       * walk because the path was already unlinked by drain time, flag
       * uncertainty to avoid misattributing the ENOENT component. */
      neg = rw_session_find_neg(s, norm);
      if (neg && (neg->stopped_early || neg->traversed_as_symlink ||
                  ((hdr->ev_flags & VFS_FL_IS_SYMLINK) != 0 && neg->leaf_enoent)))
        s->uncertain_events++;
      /* If unlinking a multiply-linked file (pre-unlink nlink > 1), surviving
       * hardlink aliases have their st_nlink and ctime mutated: attribute all
       * known surviving aliases as written, and downgrade rw_sets_exact if any
       * surviving pre-existing alias was not observed by this session. */
      if (hdr->ev_type == VFS_EV_UNLINK && hdr->ino != 0 && hdr->nlink > 1) {
        struct rw_inode_entry *ie = rw_session_find_inode(s, hdr->s_dev, hdr->ino);
        size_t known = count_inode_paths(ie);
        bool norm_bound = false;
        if (ie) {
          for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
            if (strcmp(p->path, norm) == 0) {
              norm_bound = true;
            } else {
              rw_apply_write_to_path(s, p->path, 0);
            }
          }
        }
        if (!norm_bound)
          known++;
        if (known < (size_t)hdr->nlink)
          s->uncertain_events++;
      }
      if (hdr->ino != 0)
        rw_session_unbind_inode_path(s, hdr->s_dev, hdr->ino, norm);
      e = rw_session_get_or_create_path(s, norm, true);
      if (e) {
        e->alive = false;
        free(e->origin_path);
        e->origin_path = NULL;
        if (!e->existed_before) {
          e->written_or_mutated = false;
          e->dir_scanned = false;
        } else {
          e->written_or_mutated = true;
        }
      }
      return 0;
    }
    case VFS_EV_MKDIR:
    case VFS_EV_SYMLINK: {
      const struct vfs_rw_path_event *ev;
      char norm[PATH_MAX];
      struct rw_path_entry *e;
      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      if (hdr->ev_type == VFS_EV_SYMLINK)
        s->saw_symlink_mutation = true;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, norm, sizeof(norm));
      if (norm[0] != '/')
        return 0;
      {
        struct rw_neg_entry *neg_sym = rw_session_find_neg(s, norm);
        if (neg_sym && (neg_sym->stopped_early || neg_sym->traversed_as_symlink))
          s->uncertain_events++;
      }
      e = rw_session_get_or_create_path(s, norm, false);
      if (e) {
        e->alive = true;
        e->written_or_mutated = true;
      }
      if (hdr->ino != 0)
        rw_session_bind_inode(s, hdr->s_dev, hdr->ino, norm);
      return 0;
    }
    case VFS_EV_RENAME: {
      const struct vfs_rw_dual_path_event *ev;
      char old_norm[PATH_MAX];
      char new_norm[PATH_MAX];
      bool dst_existed = (hdr->ev_flags & VFS_FL_DST_EXISTED) != 0;
      bool is_exchange = (hdr->ev_flags & VFS_FL_RENAME_EXCHANGE) != 0;
      bool is_dir = (hdr->ev_flags & VFS_FL_IS_DIR) != 0;
      struct rw_path_entry *old_e = NULL;
      struct rw_path_entry *new_e = NULL;

      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, old_norm, sizeof(old_norm));
      normalize_session_path_flags(s, ev->path2, hdr->ev_flags, new_norm, sizeof(new_norm));
      if (old_norm[0] != '/' || new_norm[0] != '/')
        return 0;

      if (strcmp(old_norm, new_norm) == 0)
        return 0;

      {
        struct rw_neg_entry *neg_old = rw_session_find_neg(s, old_norm);
        struct rw_neg_entry *neg_new = rw_session_find_neg(s, new_norm);
        bool is_sym = (hdr->ev_flags & VFS_FL_IS_SYMLINK) != 0;
        if ((neg_old && (neg_old->stopped_early || neg_old->traversed_as_symlink ||
                         (is_sym && neg_old->leaf_enoent))) ||
            (neg_new && (neg_new->stopped_early || neg_new->traversed_as_symlink ||
                         (is_sym && neg_new->leaf_enoent))))
          s->uncertain_events++;
      }

      if (is_exchange) {
        old_e = rw_session_get_or_create_path(s, old_norm, true);
        new_e = rw_session_get_or_create_path(s, new_norm, true);
        if (old_e && new_e) {
          char *tmp_origin = old_e->origin_path;
          bool tmp_trunc = old_e->truncated_before_read;
          old_e->origin_path = new_e->origin_path;
          old_e->truncated_before_read = new_e->truncated_before_read;
          new_e->origin_path = tmp_origin;
          new_e->truncated_before_read = tmp_trunc;
          old_e->alive = true;
          old_e->written_or_mutated = true;
          new_e->alive = true;
          new_e->written_or_mutated = true;
        }
        if (hdr->ino != 0) {
          rw_session_unbind_inode_path(s, hdr->s_dev, hdr->ino, old_norm);
          rw_session_bind_inode(s, hdr->s_dev, hdr->ino, new_norm);
        }
        if (ev->ino2 != 0) {
          rw_session_unbind_inode_path(s, hdr->s_dev, ev->ino2, new_norm);
          rw_session_bind_inode(s, hdr->s_dev, ev->ino2, old_norm);
        }
        if (is_dir)
          s->uncertain_events++;
        return 0;
      }

      old_e = rw_session_get_or_create_path(s, old_norm, true);
      char *transferred_origin = NULL;
      bool transferred_trunc = true;
      bool old_existed = true;
      if (old_e) {
        old_existed = old_e->existed_before;
        transferred_origin = old_e->origin_path;
        transferred_trunc = old_e->truncated_before_read;
        old_e->origin_path = NULL;
        old_e->alive = false;
        if (!old_e->existed_before) {
          old_e->written_or_mutated = false;
          old_e->dir_scanned = false;
        } else {
          old_e->written_or_mutated = true;
        }
      }

      new_e = rw_session_get_or_create_path(s, new_norm, dst_existed);
      if (new_e) {
        new_e->alive = true;
        new_e->written_or_mutated = true;
        free(new_e->origin_path);
        new_e->origin_path = transferred_origin;
        new_e->truncated_before_read = (transferred_origin == NULL) ? true : transferred_trunc;
      } else {
        free(transferred_origin);
      }

      if (hdr->ino != 0) {
        rw_session_unbind_inode_path(s, hdr->s_dev, hdr->ino, old_norm);
        rw_session_bind_inode(s, hdr->s_dev, hdr->ino, new_norm);
      }
      if (dst_existed && ev->ino2 != 0 && ev->ino2 != hdr->ino) {
        /* Overwriting an existing hardlink (pre-rename nlink > 1) mutates
         * surviving aliases' st_nlink and ctime, identical to unlink(). */
        if (hdr->nlink > 1) {
          struct rw_inode_entry *ie2 = rw_session_find_inode(s, hdr->s_dev, ev->ino2);
          size_t known2 = count_inode_paths(ie2);
          bool new_bound = false;
          if (ie2) {
            for (struct rw_inode_path *p = ie2->paths; p; p = p->next) {
              if (strcmp(p->path, new_norm) == 0) {
                new_bound = true;
              } else {
                rw_apply_write_to_path(s, p->path, 0);
              }
            }
          }
          if (!new_bound)
            known2++;
          if (known2 < (size_t)hdr->nlink)
            s->uncertain_events++;
        }
        rw_session_unbind_inode_path(s, hdr->s_dev, ev->ino2, new_norm);
      }
      if (is_dir) {
        rw_rewrite_dir_descendants(s, old_norm, new_norm);
        if (old_existed) {
          /* Unenumerated pre-existing children inside old_norm may be read via
           * new_norm later without an origin_path entry. Flag uncertainty so
           * callers never treat a pre-existing directory rename as exact. */
          s->uncertain_events++;
        }
      }
      return 0;
    }
    case VFS_EV_LINK: {
      const struct vfs_rw_dual_path_event *ev;
      char old_norm[PATH_MAX];
      char new_norm[PATH_MAX];
      struct rw_path_entry *old_e = NULL;
      struct rw_path_entry *new_e = NULL;

      if (data_sz < sizeof(*ev))
        return 0;
      ev = data;
      normalize_session_path_flags(s, ev->path, hdr->ev_flags, old_norm, sizeof(old_norm));
      normalize_session_path_flags(s, ev->path2, hdr->ev_flags, new_norm, sizeof(new_norm));
      if (old_norm[0] == '/') {
        old_e = rw_session_get_or_create_path(s, old_norm, true);
        if (old_e) {
          if (path_is_inside_workspace(s, old_norm))
            rw_mark_origin_read(s, old_e);
          /* link(a, b) mutates a's st_nlink and ctime, conflicting with stat(a). */
          old_e->written_or_mutated = true;
        }
        if (hdr->ino != 0) {
          rw_session_bind_inode(s, hdr->s_dev, hdr->ino, old_norm);
          struct rw_inode_entry *ie = rw_session_find_inode(s, hdr->s_dev, hdr->ino);
          if (hdr->nlink > 0)
            check_hardlink_uncertainty(s, ie, hdr->nlink);
          if (ie) {
            for (struct rw_inode_path *p = ie->paths; p; p = p->next) {
              if (strcmp(p->path, old_norm) != 0)
                rw_apply_write_to_path(s, p->path, 0);
            }
          }
        }
      }
      if (new_norm[0] == '/') {
        new_e = rw_session_get_or_create_path(s, new_norm, false);
        if (new_e) {
          new_e->alive = true;
          new_e->written_or_mutated = true;
          if (old_e && old_e->origin_path) {
            char *dup = strdup(old_e->origin_path);
            if (dup) {
              free(new_e->origin_path);
              new_e->origin_path = dup;
              new_e->truncated_before_read = old_e->truncated_before_read;
            } else {
              s->uncertain_events++;
            }
          }
        }
        if (hdr->ino != 0)
          rw_session_bind_inode(s, hdr->s_dev, hdr->ino, new_norm);
      }
      return 0;
    }
    default:
      return 0;
  }
}

static void handle_fb_rw_event(
  struct helper_state *state,
  const struct fs_event *event,
  const char *primary_path,
  const char *fd_resolved_path
)
{
  struct exec_rw_session *s;
  const char *raw_path;
  char norm[PATH_MAX];
  struct rw_path_entry *e;

  if (event->exec_id == 0)
    return;
  s = find_exec_session(state, event->exec_id);
  if (!s || s->use_btf_vfs)
    return;
  s->raw_events++;

  if (event->syscall_nr == __NR_getdents64
#ifdef __NR_getdents
      || event->syscall_nr == __NR_getdents
#endif
  ) {
    raw_path = (fd_resolved_path && fd_resolved_path[0] != '\0') ? fd_resolved_path : primary_path;
    normalize_session_path(s, raw_path, norm, sizeof(norm));
    if (norm[0] == '/' && path_is_inside_workspace(s, norm)) {
      e = rw_session_get_or_create_path(s, norm, true);
      if (e)
        e->dir_scanned = true;
    }
    return;
  }

  /* open / openat / openat2 read capture for non-BTF tracepoint_fallback */
  if ((event->flags & O_ACCMODE) == O_WRONLY)
    return;
  if ((event->flags & (O_CREAT | O_TRUNC)) != 0)
    return;
  raw_path = (primary_path && primary_path[0] != '\0') ? primary_path : fd_resolved_path;
  normalize_session_path(s, raw_path, norm, sizeof(norm));
  if (norm[0] != '/' || !path_is_inside_workspace(s, norm))
    return;
  e = rw_session_get_or_create_path(s, norm, true);
  if (e && e->existed_before)
    e->read_preexisting = true;
}

static int update_bpf_u32_counter(int map_fd, uint32_t value)
{
  uint32_t zero = 0;
  if (map_fd < 0)
    return -1;
  return bpf_map_update_elem(map_fd, &zero, &value, BPF_ANY);
}

static void fence_exec_session_bpf(struct helper_state *state, struct exec_rw_session *s)
{
  if (s->use_btf_vfs) {
    if (state->vfs_active_execs_fd >= 0)
      bpf_map_delete_elem(state->vfs_active_execs_fd, &s->exec_id);
    if (s->exec_cgroup_id != 0 && state->vfs_exec_cgroups_fd >= 0)
      bpf_map_delete_elem(state->vfs_exec_cgroups_fd, &s->exec_cgroup_id);
    if (s->root_pid != 0 && state->vfs_exec_pids_fd >= 0)
      bpf_map_delete_elem(state->vfs_exec_pids_fd, &s->root_pid);
    if (state->vfs_active_sessions > 0)
      state->vfs_active_sessions--;
    update_bpf_u32_counter(state->vfs_active_count_fd, state->vfs_active_sessions);
  } else {
    if (state->fb_active_execs_fd >= 0)
      bpf_map_delete_elem(state->fb_active_execs_fd, &s->exec_id);
    if (s->exec_cgroup_id != 0 && state->fb_exec_cgroups_fd >= 0)
      bpf_map_delete_elem(state->fb_exec_cgroups_fd, &s->exec_cgroup_id);
    if (s->root_pid != 0 && state->fb_exec_pids_fd >= 0)
      bpf_map_delete_elem(state->fb_exec_pids_fd, &s->root_pid);
    if (state->fb_active_sessions > 0)
      state->fb_active_sessions--;
    update_bpf_u32_counter(state->fb_active_count_fd, state->fb_active_sessions);
  }
}

static void detach_and_free_session(struct helper_state *state, struct exec_rw_session *target)
{
  struct exec_rw_session **pp = &state->exec_sessions;
  while (*pp) {
    if (*pp == target) {
      *pp = target->next;
      break;
    }
    pp = &(*pp)->next;
  }
  free_exec_session(target);
}

static uint64_t read_and_clear_session_drops(
  struct helper_state *state,
  const struct exec_rw_session *s,
  uint64_t *uncertain_out
)
{
  uint64_t drops = 0;
  uint64_t unc = s->uncertain_events;
  int fd = s->use_btf_vfs ? state->vfs_session_drops_fd : state->fb_session_drops_fd;
  if (fd >= 0) {
    if (bpf_map_lookup_elem(fd, &s->exec_id, &drops) != 0) {
      drops = 0;
      unc++;
    }
    bpf_map_delete_elem(fd, &s->exec_id);
  } else {
    unc++;
  }
  if (s->use_btf_vfs) {
    uint64_t bpf_unc = 0;
    if (state->vfs_session_uncertain_fd >= 0) {
      if (bpf_map_lookup_elem(state->vfs_session_uncertain_fd, &s->exec_id, &bpf_unc) != 0)
        unc++;
      else
        unc += bpf_unc;
      bpf_map_delete_elem(state->vfs_session_uncertain_fd, &s->exec_id);
    } else {
      unc++;
    }
    if (state->vfs_session_submitted_fd >= 0)
      bpf_map_delete_elem(state->vfs_session_submitted_fd, &s->exec_id);
  }
  if (s->inode_buckets) {
    for (size_t i = 0; i < s->inode_bucket_cap; i++) {
      for (struct rw_inode_entry *ie = s->inode_buckets[i]; ie; ie = ie->next) {
        if (!ie->ever_seen && ie->pending_write_flags != 0)
          unc++;
      }
    }
  }
  if (uncertain_out)
    *uncertain_out = unc;
  return drops;
}

static void emit_exec_rw_result(
  uint64_t req_id,
  const struct exec_rw_session *s,
  uint64_t drops,
  uint64_t uncertain,
  bool collect
)
{
  bool first;

  printf("{\"kind\":\"exec_rw_result\",\"req_id\":%llu,\"exec_id\":%u,\"backend\":\"%s\",\"ringbuf_drops\":%llu,\"uncertain_events\":%llu,\"raw_events\":%llu,\"reads\":[",
         (unsigned long long)req_id,
         s->exec_id,
         s->use_btf_vfs ? "btf_vfs" : "tracepoint_fallback",
         (unsigned long long)drops,
         (unsigned long long)uncertain,
         (unsigned long long)s->raw_events);

  if (collect && s->path_buckets) {
    first = true;
    for (size_t i = 0; i < s->path_bucket_cap; i++) {
      for (struct rw_path_entry *e = s->path_buckets[i]; e; e = e->next) {
        if (e->existed_before && e->read_preexisting) {
          if (!first)
            fputc(',', stdout);
          json_print_string_or_null(e->path);
          first = false;
        }
      }
    }
  }

  fputs("],\"writes\":[", stdout);
  if (collect && s->path_buckets) {
    first = true;
    for (size_t i = 0; i < s->path_bucket_cap; i++) {
      for (struct rw_path_entry *e = s->path_buckets[i]; e; e = e->next) {
        bool net_write = (e->existed_before && (!e->alive || e->written_or_mutated)) ||
                         (!e->existed_before && e->alive);
        if (net_write) {
          if (!first)
            fputc(',', stdout);
          json_print_string_or_null(e->path);
          first = false;
        }
      }
    }
  }

  fputs("],\"dirs\":[", stdout);
  if (collect && s->path_buckets) {
    first = true;
    for (size_t i = 0; i < s->path_bucket_cap; i++) {
      for (struct rw_path_entry *e = s->path_buckets[i]; e; e = e->next) {
        if (e->dir_scanned && (e->existed_before || e->alive)) {
          if (!first)
            fputc(',', stdout);
          json_print_string_or_null(e->path);
          first = false;
        }
      }
    }
  }

  fputs("],\"neg_reads\":[", stdout);
  if (collect && s->neg_buckets) {
    first = true;
    for (size_t i = 0; i < s->neg_bucket_cap; i++) {
      for (struct rw_neg_entry *e = s->neg_buckets[i]; e; e = e->next) {
        if (!e->is_neg_read)
          continue;
        if (!first)
          fputc(',', stdout);
        json_print_string_or_null(e->path);
        first = false;
      }
    }
  }

  fputs("]}\n", stdout);
  fflush(stdout);
}

static void process_ctrl_req(
  struct helper_state *state,
  const struct ctrl_req *req,
  struct ring_buffer *rb,
  struct ring_buffer *vfs_rb
)
{
  switch (req->kind) {
    case CTRL_REQ_CAPABILITIES:
      printf("{\"kind\":\"capabilities_ack\",\"req_id\":%llu,\"btf_vfs_available\":%s,\"rw_schema_version\":2}\n",
             (unsigned long long)req->req_id,
             state->vfs_available ? "true" : "false");
      fflush(stdout);
      return;

    case CTRL_REQ_BEGIN_EXEC_RW: {
      struct exec_rw_session *existing = find_exec_session(state, req->exec_id);
      struct exec_rw_session *s;
      bool use_btf = state->vfs_available;
      uint8_t one = 1;

      if (strcmp(req->backend, "tracepoint_fallback") == 0)
        use_btf = false;
      else if (strcmp(req->backend, "btf_vfs") == 0 && !state->vfs_available)
        use_btf = false;

      if (existing) {
        printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":false,\"error\":\"exec_id_in_use\"}\n",
               (unsigned long long)req->req_id, req->exec_id);
        fflush(stdout);
        return;
      }

      s = calloc(1, sizeof(*s));
      if (!s) {
        printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":false,\"error\":\"oom\"}\n",
               (unsigned long long)req->req_id, req->exec_id);
        fflush(stdout);
        return;
      }
      s->exec_id = req->exec_id;
      snprintf(s->sandbox_id, sizeof(s->sandbox_id), "%s", req->sandbox_id);
      s->exec_cgroup_id = req->exec_cgroup_id;
      s->root_pid = req->root_pid;
      s->rootfs_s_dev = req->rootfs_s_dev;
      s->workspace_s_dev = req->workspace_s_dev;
      s->workspace_root_ino = req->workspace_root_ino;
      if (req->max_keys > 0) {
        size_t scaled = (req->max_keys > (UINT64_MAX / 16)) ? (1U << 20) : (size_t)(req->max_keys * 16);
        if (scaled < 65536)
          scaled = 65536;
        if (scaled > (1U << 20))
          scaled = (1U << 20);
        s->max_entries_cap = scaled;
      } else {
        s->max_entries_cap = (1U << 20);
      }
      snprintf(s->rootfs_mountpoint, sizeof(s->rootfs_mountpoint), "%s", req->rootfs_mountpoint);
      s->rootfs_mountpoint_len = strlen(s->rootfs_mountpoint);
      while (s->rootfs_mountpoint_len > 1 && s->rootfs_mountpoint[s->rootfs_mountpoint_len - 1] == '/')
        s->rootfs_mountpoint[--s->rootfs_mountpoint_len] = '\0';
      if (strcmp(s->rootfs_mountpoint, "/") == 0) {
        s->rootfs_mountpoint[0] = '\0';
        s->rootfs_mountpoint_len = 0;
      }
      snprintf(s->workspace_dir, sizeof(s->workspace_dir), "%s",
               req->workspace_dir[0] ? req->workspace_dir : "/work");
      s->workspace_dir_len = strlen(s->workspace_dir);
      while (s->workspace_dir_len > 1 && s->workspace_dir[s->workspace_dir_len - 1] == '/')
        s->workspace_dir[--s->workspace_dir_len] = '\0';

      s->use_btf_vfs = use_btf;
      s->include_tmp_writes = req->include_tmp_writes;
      s->path_bucket_cap = RW_INIT_BUCKETS;
      s->path_buckets = calloc(s->path_bucket_cap, sizeof(*s->path_buckets));
      s->neg_bucket_cap = RW_INIT_BUCKETS;
      s->neg_buckets = calloc(s->neg_bucket_cap, sizeof(*s->neg_buckets));
      s->inode_bucket_cap = RW_INIT_BUCKETS;
      s->inode_buckets = calloc(s->inode_bucket_cap, sizeof(*s->inode_buckets));
      if (!s->path_buckets || !s->neg_buckets || !s->inode_buckets) {
        free_exec_session(s);
        printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":false,\"error\":\"oom\"}\n",
               (unsigned long long)req->req_id, req->exec_id);
        fflush(stdout);
        return;
      }

      s->next = state->exec_sessions;
      state->exec_sessions = s;

      int map_err = 0;
      if (use_btf) {
        bool ws_in_tmp = (strcmp(s->workspace_dir, "/tmp") == 0 ||
                          strncmp(s->workspace_dir, "/tmp/", 5) == 0 ||
                          strcmp(s->workspace_dir, "/var/tmp") == 0 ||
                          strncmp(s->workspace_dir, "/var/tmp/", 9) == 0);
        bool ws_in_ro_sys = (strcmp(s->workspace_dir, "/") == 0 ||
                             strcmp(s->workspace_dir, "/usr") == 0 ||
                             strncmp(s->workspace_dir, "/usr/", 5) == 0 ||
                             strcmp(s->workspace_dir, "/lib") == 0 ||
                             strncmp(s->workspace_dir, "/lib/", 5) == 0 ||
                             strcmp(s->workspace_dir, "/lib64") == 0 ||
                             strncmp(s->workspace_dir, "/lib64/", 7) == 0 ||
                             strcmp(s->workspace_dir, "/lib32") == 0 ||
                             strncmp(s->workspace_dir, "/lib32/", 7) == 0 ||
                             strcmp(s->workspace_dir, "/bin") == 0 ||
                             strncmp(s->workspace_dir, "/bin/", 5) == 0 ||
                             strcmp(s->workspace_dir, "/sbin") == 0 ||
                             strncmp(s->workspace_dir, "/sbin/", 6) == 0);
        uint32_t cfg_flags = ((ws_in_tmp || s->include_tmp_writes) ? 0U : VFS_CFG_SKIP_TMP) |
                             (ws_in_ro_sys ? 0U : VFS_CFG_SKIP_RO_SYS);
        struct vfs_exec_cfg cfg = {
          .exec_id = s->exec_id,
          .rootfs_s_dev = s->rootfs_s_dev,
          .workspace_s_dev = s->workspace_s_dev,
          .cfg_flags = cfg_flags,
          .workspace_root_ino = s->workspace_root_ino,
        };
        uint64_t zero64 = 0;
        if (state->vfs_session_drops_fd < 0 ||
            bpf_map_update_elem(state->vfs_session_drops_fd, &s->exec_id, &zero64, BPF_ANY) != 0)
          map_err = -1;
        if (map_err == 0 && (state->vfs_session_uncertain_fd < 0 ||
            bpf_map_update_elem(state->vfs_session_uncertain_fd, &s->exec_id, &zero64, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && (state->vfs_session_submitted_fd < 0 ||
            bpf_map_update_elem(state->vfs_session_submitted_fd, &s->exec_id, &zero64, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && (state->vfs_active_execs_fd < 0 ||
            bpf_map_update_elem(state->vfs_active_execs_fd, &s->exec_id, &one, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->exec_cgroup_id != 0 &&
            (state->vfs_exec_cgroups_fd < 0 ||
             bpf_map_update_elem(state->vfs_exec_cgroups_fd, &s->exec_cgroup_id, &cfg, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->root_pid != 0 &&
            (state->vfs_exec_pids_fd < 0 ||
             bpf_map_update_elem(state->vfs_exec_pids_fd, &s->root_pid, &cfg, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->exec_cgroup_id == 0 && s->root_pid == 0)
          map_err = -1;
        if (map_err == 0 &&
            update_bpf_u32_counter(state->vfs_active_count_fd, state->vfs_active_sessions + 1) != 0)
          map_err = -1;
        if (map_err != 0) {
          if (state->vfs_active_execs_fd >= 0)
            bpf_map_delete_elem(state->vfs_active_execs_fd, &s->exec_id);
          if (s->exec_cgroup_id != 0 && state->vfs_exec_cgroups_fd >= 0)
            bpf_map_delete_elem(state->vfs_exec_cgroups_fd, &s->exec_cgroup_id);
          if (s->root_pid != 0 && state->vfs_exec_pids_fd >= 0)
            bpf_map_delete_elem(state->vfs_exec_pids_fd, &s->root_pid);
          if (state->vfs_session_drops_fd >= 0)
            bpf_map_delete_elem(state->vfs_session_drops_fd, &s->exec_id);
          if (state->vfs_session_uncertain_fd >= 0)
            bpf_map_delete_elem(state->vfs_session_uncertain_fd, &s->exec_id);
          if (state->vfs_session_submitted_fd >= 0)
            bpf_map_delete_elem(state->vfs_session_submitted_fd, &s->exec_id);
          detach_and_free_session(state, s);
          printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":false,\"error\":\"bpf_map_update_failed\"}\n",
                 (unsigned long long)req->req_id, req->exec_id);
          fflush(stdout);
          return;
        }
        state->vfs_active_sessions++;
      } else {
        uint64_t zero64 = 0;
        if (state->fb_session_drops_fd < 0 ||
            bpf_map_update_elem(state->fb_session_drops_fd, &s->exec_id, &zero64, BPF_ANY) != 0)
          map_err = -1;
        if (map_err == 0 && (state->fb_active_execs_fd < 0 ||
            bpf_map_update_elem(state->fb_active_execs_fd, &s->exec_id, &one, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->exec_cgroup_id != 0 &&
            (state->fb_exec_cgroups_fd < 0 ||
             bpf_map_update_elem(state->fb_exec_cgroups_fd, &s->exec_cgroup_id, &s->exec_id, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->root_pid != 0 &&
            (state->fb_exec_pids_fd < 0 ||
             bpf_map_update_elem(state->fb_exec_pids_fd, &s->root_pid, &s->exec_id, BPF_ANY) != 0))
          map_err = -1;
        if (map_err == 0 && s->exec_cgroup_id == 0 && s->root_pid == 0)
          map_err = -1;
        if (map_err == 0 &&
            update_bpf_u32_counter(state->fb_active_count_fd, state->fb_active_sessions + 1) != 0)
          map_err = -1;
        if (map_err != 0) {
          if (state->fb_active_execs_fd >= 0)
            bpf_map_delete_elem(state->fb_active_execs_fd, &s->exec_id);
          if (s->exec_cgroup_id != 0 && state->fb_exec_cgroups_fd >= 0)
            bpf_map_delete_elem(state->fb_exec_cgroups_fd, &s->exec_cgroup_id);
          if (s->root_pid != 0 && state->fb_exec_pids_fd >= 0)
            bpf_map_delete_elem(state->fb_exec_pids_fd, &s->root_pid);
          if (state->fb_session_drops_fd >= 0)
            bpf_map_delete_elem(state->fb_session_drops_fd, &s->exec_id);
          detach_and_free_session(state, s);
          printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":false,\"error\":\"bpf_map_update_failed\"}\n",
                 (unsigned long long)req->req_id, req->exec_id);
          fflush(stdout);
          return;
        }
        state->fb_active_sessions++;
      }

      printf("{\"kind\":\"exec_rw_begin_ack\",\"req_id\":%llu,\"exec_id\":%u,\"ok\":true,\"backend\":\"%s\"}\n",
             (unsigned long long)req->req_id,
             s->exec_id,
             use_btf ? "btf_vfs" : "tracepoint_fallback");
      fflush(stdout);
      return;
    }

    case CTRL_REQ_END_EXEC_RW: {
      struct exec_rw_session *s = find_exec_session(state, req->exec_id);
      uint64_t drops = 0;
      uint64_t uncertain = 0;
      if (!s) {
        printf("{\"kind\":\"exec_rw_result\",\"req_id\":%llu,\"exec_id\":%u,\"backend\":\"unavailable\",\"ringbuf_drops\":0,\"uncertain_events\":1,\"raw_events\":0,\"reads\":[],\"writes\":[],\"dirs\":[],\"neg_reads\":[]}\n",
               (unsigned long long)req->req_id, req->exec_id);
        fflush(stdout);
        return;
      }
      /* Fence kernel hooks FIRST so no new events enter ringbuf for this exec_id,
       * then drain until this session's consumed raw_events reaches its kernel
       * vfs_session_submitted counter (or a bounded 50ms deadline expires and
       * conservatively increments uncertain_events). */
      fence_exec_session_bpf(state, s);
      if (s->use_btf_vfs && vfs_rb) {
        uint64_t submitted = 0;
        bool have_submitted =
          (state->vfs_session_submitted_fd >= 0 &&
           bpf_map_lookup_elem(state->vfs_session_submitted_fd, &s->exec_id, &submitted) == 0);
        if (!have_submitted)
          s->uncertain_events++;
        uint64_t deadline_us = monotonic_us() + 50000ULL;
        for (;;) {
          int n = ring_buffer__consume(vfs_rb);
          if (n < 0) {
            s->uncertain_events++;
            break;
          }
          if (have_submitted) {
            uint64_t latest = submitted;
            if (bpf_map_lookup_elem(state->vfs_session_submitted_fd, &s->exec_id, &latest) == 0)
              submitted = latest;
            if (s->raw_events >= submitted)
              break;
          } else if (n == 0) {
            break;
          }
          if (monotonic_us() >= deadline_us)
            break;
          if (n > 0)
            continue;
          usleep(50);
        }
        if (have_submitted) {
          uint64_t final_submitted = submitted;
          if (bpf_map_lookup_elem(state->vfs_session_submitted_fd, &s->exec_id, &final_submitted) != 0 ||
              s->raw_events < final_submitted) {
            s->uncertain_events++;
          }
        }
      }
      if (!s->use_btf_vfs && rb) {
        int n;
        while ((n = ring_buffer__consume(rb)) > 0) {}
        if (n < 0)
          s->uncertain_events++;
        if (state->fb_active_sessions > 0) {
          uint64_t prev_raw = s->raw_events;
          for (int pass = 0; pass < 10; pass++) {
            usleep(50);
            while ((n = ring_buffer__consume(rb)) > 0) {}
            if (n < 0) {
              s->uncertain_events++;
              break;
            }
            bool saw_self = (s->raw_events > prev_raw);
            prev_raw = s->raw_events;
            if (pass >= 1 && !saw_self)
              break;
          }
        }
      }
      drops = read_and_clear_session_drops(state, s, &uncertain);
      emit_exec_rw_result(req->req_id, s, drops, uncertain, req->collect);
      detach_and_free_session(state, s);
      return;
    }

    case CTRL_REQ_ABORT_SANDBOX_RW: {
      struct exec_rw_session *s = state->exec_sessions;
      while (s) {
        struct exec_rw_session *next = s->next;
        if (req->sandbox_id[0] != '\0' && strcmp(s->sandbox_id, req->sandbox_id) == 0) {
          uint64_t ignored_unc = 0;
          fence_exec_session_bpf(state, s);
          read_and_clear_session_drops(state, s, &ignored_unc);
          detach_and_free_session(state, s);
        }
        s = next;
      }
      return;
    }
  }
}

static int handle_event(void *ctx, void *data, size_t data_sz)
{
  struct helper_state *state = ctx;
  const struct fs_event *event = data;
  char sandbox_id[128];
  char fd_kind[16] = "";
  char primary_path[PATH_MAX] = "";
  char secondary_path[PATH_MAX] = "";
  char fd_resolved_path[PATH_MAX] = "";
  char ts[64];
  struct stat st = {};
  struct stat path_st = {};
  bool have_identity = false;
  uint64_t device = 0;
  uint64_t inode = 0;

  if (data_sz < sizeof(*event))
    return 0;

  /* Route non-BTF tracepoint_fallback RW events before coarse dirty-tracking filters. */
  if (event->exec_id != 0 && event->fb_kind != FB_KIND_DIRTY_ONLY) {
    resolve_event_path(event->pid, event->dirfd_primary, event->path, primary_path, sizeof(primary_path));
    if (event->syscall_nr == __NR_getdents64
#ifdef __NR_getdents
        || event->syscall_nr == __NR_getdents
#endif
    ) {
      resolve_fd_identity(
        event->pid,
        event->fd,
        fd_resolved_path,
        sizeof(fd_resolved_path),
        fd_kind,
        sizeof(fd_kind),
        &st
      );
    }
    handle_fb_rw_event(state, event, primary_path, fd_resolved_path);
    if (event->fb_kind == FB_KIND_RW_ONLY)
      return 0;
  }

  if (find_sandbox_id(state, event->cgroup_id, sandbox_id, sizeof(sandbox_id)) != 0)
    return 0;

  /* Count only events that belong to a registered sandbox (the path
   * that actually performs /proc syscalls + stdout write). Events for
   * unregistered cgroups return above and cost ~zero. */
  state->events_since_prev_sync++;

  if (primary_path[0] == '\0')
    resolve_event_path(event->pid, event->dirfd_primary, event->path, primary_path, sizeof(primary_path));
  resolve_event_path(
    event->pid,
    event->dirfd_secondary,
    event->path_secondary,
    secondary_path,
    sizeof(secondary_path)
  );

  /* Per-sandbox path-prefix filter: drop events whose target path is
   * under a host-side helper directory the daemon registered up-front
   * (CRIU's per-sandbox dump.log, runc's state metadata, etc.). These
   * writes get attributed to the sandbox cgroup because the calling
   * task transiently joined it (CRIU parasite injected into container
   * processes, runc init helpers); they are not real sandbox state
   * changes. Filtering here in the C helper saves the JSON
   * serialization + Python parse + per-event sandbox_lock acquisition
   * downstream — at the cost of one strlen + one memcmp per registered
   * prefix, both well-bounded. */
  if (
    (primary_path[0] != '\0' &&
     path_matches_ignored_prefix(state, event->cgroup_id, primary_path)) ||
    (secondary_path[0] != '\0' &&
     path_matches_ignored_prefix(state, event->cgroup_id, secondary_path))
  )
    return 0;

  /* Per-sandbox process-ignore-rule filter. Drops events whose pid
   * identity matches a registered fs-eligible (scope=all) rule, so
   * tmux pane bash / sleep / etc. never produce JSON-encoded events
   * to begin with. We do this BEFORE fd_kind resolution so matched
   * events skip the stat() syscalls too. */
  if (event->pid > 0 && pid_matches_sandbox_rules(state, event->cgroup_id, event->pid))
    return 0;

  if (resolve_fd_identity(
        event->pid,
        event->fd,
        fd_resolved_path,
        sizeof(fd_resolved_path),
        fd_kind,
        sizeof(fd_kind),
        &st
      ) == 0) {
    device = (uint64_t)st.st_dev;
    inode = (uint64_t)st.st_ino;
    have_identity = true;
  } else if (
    (event->syscall_nr == __NR_rename || event->syscall_nr == __NR_renameat || event->syscall_nr == __NR_renameat2 ||
     event->syscall_nr == __NR_link || event->syscall_nr == __NR_linkat || event->syscall_nr == __NR_symlink ||
     event->syscall_nr == __NR_symlinkat) &&
    resolve_path_identity(secondary_path, &path_st) == 0
  ) {
    device = (uint64_t)path_st.st_dev;
    inode = (uint64_t)path_st.st_ino;
    if (fd_kind[0] == '\0')
      fd_kind_from_mode(path_st.st_mode, fd_kind, sizeof(fd_kind));
    have_identity = true;
  } else if (resolve_path_identity(primary_path, &path_st) == 0) {
    device = (uint64_t)path_st.st_dev;
    inode = (uint64_t)path_st.st_ino;
    if (fd_kind[0] == '\0')
      fd_kind_from_mode(path_st.st_mode, fd_kind, sizeof(fd_kind));
    have_identity = true;
  }

  /* Drop non-countable events at the helper instead of downstream in
   * Python. Identical decision tree to server.py:_is_countable_fs_event;
   * the duplicate Python check stays in place as a belt-and-suspenders
   * for any path that could regress (e.g. someone bypassing the helper
   * with a unit-test stub). */
  const char *countable_primary_path = primary_path[0] != '\0' ? primary_path : fd_resolved_path;
  if (!is_countable_fs_event(
        event->syscall_nr,
        event->flags,
        event->fd,
        fd_kind,
        countable_primary_path,
        secondary_path
      ))
    return 0;

  /* Final filter: collapse duplicate (cgroup, syscall, paths) events
   * within a short time window. Burst-y workloads emit thousands of
   * writes against the same path; Python folds them into one
   * `live_dirty_entries` row anyway, so emitting more than one per
   * path-window is wasted IPC + decode. Skipped for non-mutation
   * targets (no path) since those would all hash to the same slot. */
  if ((primary_path[0] != '\0' || secondary_path[0] != '\0') &&
      coalesce_event(event->cgroup_id, event->syscall_nr, primary_path, secondary_path))
    return 0;

  format_now_iso8601(ts, sizeof(ts));
  printf("{\"cgroup_id\":%llu", (unsigned long long)event->cgroup_id);
  printf(",\"fd\":%d", event->fd);
  printf(",\"fd_kind\":");
  json_print_string_or_null(fd_kind[0] == '\0' ? NULL : fd_kind);
  printf(",\"flags\":%llu", (unsigned long long)event->flags);
  if (have_identity) {
    printf(",\"device\":%llu", (unsigned long long)device);
    printf(",\"inode\":%llu", (unsigned long long)inode);
  } else {
    printf(",\"device\":null,\"inode\":null");
  }
  printf(",\"kind\":\"filesystem_change\"");
  printf(",\"path\":");
  if (primary_path[0] != '\0')
    json_print_string_or_null(primary_path);
  else if (fd_resolved_path[0] != '\0')
    json_print_string_or_null(fd_resolved_path);
  else
    json_print_string_or_null(NULL);
  printf(",\"path_secondary\":");
  json_print_string_or_null(secondary_path[0] == '\0' ? NULL : secondary_path);
  printf(",\"pid\":%u", event->pid);
  printf(",\"sandbox_id\":");
  json_print_string_or_null(sandbox_id);
  printf(",\"syscall\":");
  json_print_string_or_null(syscall_name(event->syscall_nr));
  printf(",\"timestamp\":");
  json_print_string_or_null(ts);
  printf("}\n");
  fflush(stdout);
  return 0;
}

static void emit_sync_ack(struct helper_state *state, uint64_t sync_id)
{
  /* Attach per-round-trip instrumentation so Python can log a latency
   * breakdown (helper drain vs worker drain) without extra syscalls. */
  printf(
    "{\"kind\":\"sync_ack\",\"sync_id\":%llu,\"drain_us\":%llu,\"events\":%llu}\n",
    (unsigned long long)sync_id,
    (unsigned long long)state->drain_us_since_prev_sync,
    (unsigned long long)state->events_since_prev_sync
  );
  fflush(stdout);
  state->drain_us_since_prev_sync = 0;
  state->events_since_prev_sync = 0;
}

static uint64_t monotonic_us(void)
{
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    return 0;
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void try_load_vfs_btf_object(
  struct helper_state *state,
  const char *exe_dir,
  struct bpf_object **vfs_obj_out,
  struct bpf_link **vfs_links,
  size_t *vfs_link_count,
  size_t max_vfs_links,
  struct ring_buffer **vfs_rb_out
)
{
  char vfs_path[640];
  const char *force_fb = getenv("CRAB_FS_MONITOR_FORCE_FALLBACK");
  struct bpf_object *vfs_obj = NULL;
  struct bpf_program *prog;
  int err;

  state->vfs_available = false;
  state->vfs_active_count_fd = -1;
  state->vfs_active_execs_fd = -1;
  state->vfs_exec_cgroups_fd = -1;
  state->vfs_exec_pids_fd = -1;
  state->vfs_ignored_pids_fd = -1;
  state->vfs_session_drops_fd = -1;
  state->vfs_session_uncertain_fd = -1;
  state->vfs_session_submitted_fd = -1;

  if (force_fb && strcmp(force_fb, "1") == 0) {
    fprintf(stderr, "btf_vfs disabled by CRAB_FS_MONITOR_FORCE_FALLBACK=1; using tracepoint_fallback\n");
    return;
  }

  if (access("/sys/kernel/btf/vmlinux", R_OK) != 0) {
    fprintf(stderr, "kernel BTF /sys/kernel/btf/vmlinux unavailable; using tracepoint_fallback\n");
    return;
  }

  snprintf(vfs_path, sizeof(vfs_path), "%s/fs_monitor_vfs.bpf.o", exe_dir);
  if (access(vfs_path, R_OK) != 0) {
    fprintf(stderr, "fs_monitor_vfs.bpf.o not found at %s; using tracepoint_fallback\n", vfs_path);
    return;
  }

  vfs_obj = bpf_object__open_file(vfs_path, NULL);
  if (libbpf_get_error(vfs_obj)) {
    fprintf(stderr, "failed to open %s (%ld); falling back to tracepoint_fallback\n",
            vfs_path, libbpf_get_error(vfs_obj));
    return;
  }

  err = bpf_object__load(vfs_obj);
  if (err != 0) {
    fprintf(stderr, "failed to load %s (%d); falling back to tracepoint_fallback\n", vfs_path, err);
    bpf_object__close(vfs_obj);
    return;
  }

  state->vfs_active_count_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_active_count");
  state->vfs_active_execs_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_active_execs");
  state->vfs_exec_cgroups_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_exec_cgroups");
  state->vfs_exec_pids_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_exec_pids");
  state->vfs_ignored_pids_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_ignored_pids");
  state->vfs_session_drops_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_session_drops");
  state->vfs_session_uncertain_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_session_uncertain");
  state->vfs_session_submitted_fd = bpf_object__find_map_fd_by_name(vfs_obj, "vfs_session_submitted");

  if (state->vfs_active_count_fd < 0 || state->vfs_active_execs_fd < 0 ||
      state->vfs_exec_cgroups_fd < 0 || state->vfs_exec_pids_fd < 0 ||
      state->vfs_session_drops_fd < 0 || state->vfs_session_uncertain_fd < 0 ||
      state->vfs_session_submitted_fd < 0) {
    fprintf(stderr, "fs_monitor_vfs.bpf.o missing required maps; falling back to tracepoint_fallback\n");
    bpf_object__close(vfs_obj);
    return;
  }

  bpf_object__for_each_program(prog, vfs_obj) {
    if (*vfs_link_count >= max_vfs_links) {
      fprintf(stderr, "too many programs in fs_monitor_vfs.bpf.o; falling back\n");
      goto fail_vfs;
    }
    struct bpf_link *link = bpf_program__attach(prog);
    if (libbpf_get_error(link)) {
      fprintf(stderr, "failed to attach VFS BPF program %s (%ld); falling back to tracepoint_fallback\n",
              bpf_program__name(prog), libbpf_get_error(link));
      goto fail_vfs;
    }
    vfs_links[(*vfs_link_count)++] = link;
  }

  *vfs_rb_out = ring_buffer__new(
    bpf_object__find_map_fd_by_name(vfs_obj, "vfs_events"),
    handle_vfs_event,
    state,
    NULL
  );
  if (!*vfs_rb_out) {
    fprintf(stderr, "failed to create VFS ring buffer (%d); falling back to tracepoint_fallback\n", -errno);
    goto fail_vfs;
  }

  *vfs_obj_out = vfs_obj;
  state->vfs_available = true;
  return;

fail_vfs:
  while (*vfs_link_count > 0)
    bpf_link__destroy(vfs_links[--(*vfs_link_count)]);
  bpf_object__close(vfs_obj);
  state->vfs_available = false;
  state->vfs_active_count_fd = -1;
  state->vfs_active_execs_fd = -1;
  state->vfs_exec_cgroups_fd = -1;
  state->vfs_exec_pids_fd = -1;
  state->vfs_ignored_pids_fd = -1;
  state->vfs_session_drops_fd = -1;
  state->vfs_session_uncertain_fd = -1;
  state->vfs_session_submitted_fd = -1;
}

int main(void)
{
  struct helper_state state = {};
  struct bpf_object *obj = NULL;
  struct bpf_object *vfs_obj = NULL;
  struct bpf_program *prog;
  struct bpf_link *links[16] = {};
  size_t link_count = 0;
  struct bpf_link *vfs_links[64] = {};
  size_t vfs_link_count = 0;
  struct ring_buffer *rb = NULL;
  struct ring_buffer *vfs_rb = NULL;
  pthread_t thread;
  bool thread_started = false;
  int err = 0;
  char exe_dir[512];
  char object_path[640];

  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  setvbuf(stdout, NULL, _IOLBF, 0);
  pthread_mutex_init(&state.lock, NULL);
  state.wakeup_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  state.ctrl_queue_cap = CTRL_QUEUE_INIT_CAPACITY;
  state.ctrl_queue = calloc(state.ctrl_queue_cap, sizeof(*state.ctrl_queue));
  if (state.wakeup_efd < 0 || !state.ctrl_queue) {
    err = -ENOMEM;
    fprintf(stderr, "failed to initialize wakeup eventfd or control queue\n");
    goto cleanup;
  }

  libbpf_set_strict_mode(LIBBPF_STRICT_ALL);
  err = current_executable_dir(exe_dir, sizeof(exe_dir));
  if (err != 0) {
    fprintf(stderr, "failed to resolve executable dir: %d\n", err);
    goto cleanup;
  }
  snprintf(object_path, sizeof(object_path), "%s/fs_monitor.bpf.o", exe_dir);

  obj = bpf_object__open_file(object_path, NULL);
  if (libbpf_get_error(obj)) {
    err = (int)libbpf_get_error(obj);
    obj = NULL;
    fprintf(stderr, "failed to open BPF object: %d\n", err);
    goto cleanup;
  }

  err = bpf_object__load(obj);
  if (err != 0) {
    fprintf(stderr, "failed to load BPF object: %d\n", err);
    goto cleanup;
  }

  state.registered_cgroups_fd = bpf_object__find_map_fd_by_name(obj, "registered_cgroups");
  if (state.registered_cgroups_fd < 0) {
    err = state.registered_cgroups_fd;
    fprintf(stderr, "failed to find registered_cgroups map: %d\n", err);
    goto cleanup;
  }

  state.ignored_pids_fd = bpf_object__find_map_fd_by_name(obj, "ignored_pids");
  if (state.ignored_pids_fd < 0) {
    err = state.ignored_pids_fd;
    fprintf(stderr, "failed to find ignored_pids map: %d\n", err);
    goto cleanup;
  }

  state.fb_active_count_fd = bpf_object__find_map_fd_by_name(obj, "fb_active_count");
  state.fb_active_execs_fd = bpf_object__find_map_fd_by_name(obj, "fb_active_execs");
  state.fb_exec_cgroups_fd = bpf_object__find_map_fd_by_name(obj, "fb_exec_cgroups");
  state.fb_exec_pids_fd = bpf_object__find_map_fd_by_name(obj, "fb_exec_pids");
  state.fb_session_drops_fd = bpf_object__find_map_fd_by_name(obj, "fb_session_drops");

  bpf_object__for_each_program(prog, obj) {
    struct bpf_link *link = bpf_program__attach(prog);
    if (libbpf_get_error(link)) {
      err = (int)libbpf_get_error(link);
      fprintf(stderr, "failed to attach program %s: %d\n", bpf_program__name(prog), err);
      goto cleanup;
    }
    links[link_count++] = link;
  }

  rb = ring_buffer__new(bpf_object__find_map_fd_by_name(obj, "events"), handle_event, &state, NULL);
  if (!rb) {
    err = -errno;
    fprintf(stderr, "failed to create ring buffer: %d\n", err);
    goto cleanup;
  }

  /* Optional BTF VFS fast-path loader; falls back cleanly to tracepoint_fallback on non-BTF kernels. */
  try_load_vfs_btf_object(
    &state,
    exe_dir,
    &vfs_obj,
    vfs_links,
    &vfs_link_count,
    sizeof(vfs_links) / sizeof(vfs_links[0]),
    &vfs_rb
  );

  if (pthread_create(&thread, NULL, stdin_loop, &state) != 0) {
    err = -errno;
    fprintf(stderr, "failed to create stdin thread: %d\n", err);
    goto cleanup;
  }
  thread_started = true;

  while (!stop_flag) {
    uint64_t sync_batch[PENDING_SYNC_CAPACITY];
    size_t sync_batch_count = 0;
    size_t sync_overflow = 0;
    struct pollfd pfds[3];
    nfds_t nfds = 0;
    int poll_rc;

    pfds[nfds].fd = state.wakeup_efd;
    pfds[nfds].events = POLLIN;
    pfds[nfds].revents = 0;
    nfds++;

    pfds[nfds].fd = ring_buffer__epoll_fd(rb);
    pfds[nfds].events = POLLIN;
    pfds[nfds].revents = 0;
    nfds++;

    if (vfs_rb) {
      pfds[nfds].fd = ring_buffer__epoll_fd(vfs_rb);
      pfds[nfds].events = POLLIN;
      pfds[nfds].revents = 0;
      nfds++;
    }

    poll_rc = poll(pfds, nfds, 50);
    if (poll_rc < 0) {
      if (errno == EINTR)
        continue;
      fprintf(stderr, "poll failed: %d\n", -errno);
      break;
    }

    if (pfds[0].revents & POLLIN) {
      uint64_t drained = 0;
      ssize_t n = read(state.wakeup_efd, &drained, sizeof(drained));
      (void)n;
    }

    if (pfds[1].revents & POLLIN) {
      uint64_t drain_start_us = monotonic_us();
      int consumed = ring_buffer__consume(rb);
      if (consumed < 0) {
        fprintf(stderr, "ring buffer consume failed: %d\n", consumed);
        break;
      }
      if (consumed > 0)
        state.drain_us_since_prev_sync += monotonic_us() - drain_start_us;
    }

    if (vfs_rb && nfds >= 3 && (pfds[2].revents & POLLIN)) {
      int vfs_consumed = ring_buffer__consume(vfs_rb);
      if (vfs_consumed < 0) {
        fprintf(stderr, "VFS ring buffer consume failed: %d\n", vfs_consumed);
        break;
      }
    }

    /* Drain any queued control requests (capabilities, begin_exec_rw, end_exec_rw, abort). */
    for (;;) {
      struct ctrl_req req;
      bool have_req = false;
      pthread_mutex_lock(&state.lock);
      if (state.ctrl_queue_count > 0) {
        req = state.ctrl_queue[state.ctrl_queue_head];
        state.ctrl_queue_head = (state.ctrl_queue_head + 1) % state.ctrl_queue_cap;
        state.ctrl_queue_count--;
        have_req = true;
      }
      if (state.ctrl_queue_overflow > 0) {
        fprintf(stderr, "ctrl queue overflow: %zu dropped\n", state.ctrl_queue_overflow);
        state.ctrl_queue_overflow = 0;
      }
      pthread_mutex_unlock(&state.lock);
      if (!have_req)
        break;
      process_ctrl_req(&state, &req, rb, vfs_rb);
    }

    pthread_mutex_lock(&state.lock);
    sync_batch_count = state.pending_sync_count;
    if (sync_batch_count > 0) {
      memcpy(sync_batch, state.pending_sync_ids, sync_batch_count * sizeof(sync_batch[0]));
      state.pending_sync_count = 0;
    }
    sync_overflow = state.pending_sync_overflow;
    state.pending_sync_overflow = 0;
    pthread_mutex_unlock(&state.lock);

    if (sync_overflow > 0)
      fprintf(stderr, "sync queue overflow: %zu syncs dropped\n", sync_overflow);

    if (sync_batch_count > 0) {
      uint64_t consume_start_us = monotonic_us();
      int consumed = ring_buffer__consume(rb);
      if (consumed < 0) {
        fprintf(stderr, "ring buffer consume failed: %d\n", consumed);
        break;
      }
      if (consumed > 0)
        state.drain_us_since_prev_sync += monotonic_us() - consume_start_us;
      for (size_t i = 0; i < sync_batch_count; i++)
        emit_sync_ack(&state, sync_batch[i]);
    }
  }

  stop_flag = 1;
  err = 0;

cleanup:
  if (thread_started)
    pthread_join(thread, NULL);
  while (state.exec_sessions) {
    struct exec_rw_session *s = state.exec_sessions;
    fence_exec_session_bpf(&state, s);
    detach_and_free_session(&state, s);
  }
  if (vfs_rb)
    ring_buffer__free(vfs_rb);
  while (vfs_link_count > 0)
    bpf_link__destroy(vfs_links[--vfs_link_count]);
  if (vfs_obj)
    bpf_object__close(vfs_obj);
  if (rb)
    ring_buffer__free(rb);
  while (link_count > 0)
    bpf_link__destroy(links[--link_count]);
  if (obj)
    bpf_object__close(obj);
  if (state.wakeup_efd >= 0)
    close(state.wakeup_efd);
  free(state.ctrl_queue);
  return err != 0;
}
