#include <asm/unistd.h>
#include <linux/bpf.h>
#include <linux/fcntl.h>
#include <stdbool.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

char LICENSE[] SEC("license") = "Dual BSD/GPL";

#define PATH_LEN 128

#define FB_KIND_DIRTY_ONLY 0U
#define FB_KIND_RW_ONLY    1U
#define FB_KIND_BOTH       2U

struct trace_event_raw_sys_enter {
  __u16 common_type;
  __u8 common_flags;
  __u8 common_preempt_count;
  __s32 common_pid;
  long id;
  unsigned long args[6];
};

struct trace_event_raw_sys_exit {
  __u16 common_type;
  __u8 common_flags;
  __u8 common_preempt_count;
  __s32 common_pid;
  long id;
  long ret;
};

struct trace_event_raw_sched_process_fork_min {
  __u16 common_type;
  __u8 common_flags;
  __u8 common_preempt_count;
  __s32 common_pid;
  char parent_comm[16];
  __s32 parent_pid;
  char child_comm[16];
  __s32 child_pid;
};

struct open_how_min {
  __u64 flags;
  __u64 mode;
  __u64 resolve;
};

struct pending_op {
  __u32 syscall_nr;
  __s32 fd;
  __s32 dirfd_primary;
  __s32 dirfd_secondary;
  __u64 flags;
  __u32 exec_id;
  __u32 dirty_tracked;
  char path[PATH_LEN];
  char path_secondary[PATH_LEN];
};

struct fs_event {
  __u64 cgroup_id;
  __u64 ts_ns;
  __u32 syscall_nr;
  __u32 pid;
  __s32 fd;
  __s32 dirfd_primary;
  __s32 dirfd_secondary;
  __u64 flags;
  __u32 exec_id;
  __u32 fb_kind;
  char path[PATH_LEN];
  char path_secondary[PATH_LEN];
};

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 65536);
  __type(key, __u64);
  __type(value, __u8);
} registered_cgroups SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 65536);
  __type(key, __u32);
  __type(value, __u8);
} ignored_pids SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 8192);
  __type(key, __u32);
  __type(value, struct pending_op);
} pending_ops SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_RINGBUF);
  __uint(max_entries, 1 << 24);
} events SEC(".maps");

/* Non-BTF tracepoint_fallback maps for per-exec ReadSet/DirScanSet tracking.
 * When fb_active_count == 0, every check short-circuits in ~3ns with zero
 * behavioral change to coarse sandbox filesystem_changed monitoring. */
struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, __u32);
} fb_active_count SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u8);
} fb_active_execs SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u64);
  __type(value, __u32);
} fb_exec_cgroups SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_LRU_HASH);
  __uint(max_entries, 65536);
  __type(key, __u32);
  __type(value, __u32);
} fb_exec_pids SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u64);
} fb_session_drops SEC(".maps");

static __always_inline bool is_registered_cgroup(__u64 cgroup_id)
{
  __u8 *value = bpf_map_lookup_elem(&registered_cgroups, &cgroup_id);
  return value != 0;
}

static __always_inline bool is_ignored_pid(__u32 tgid)
{
  __u8 *value = bpf_map_lookup_elem(&ignored_pids, &tgid);
  return value != 0;
}

static __always_inline bool fb_has_active_sessions(void)
{
  __u32 zero = 0;
  __u32 *count = bpf_map_lookup_elem(&fb_active_count, &zero);
  return count != 0 && *count != 0;
}

static __always_inline __u32 fb_lookup_exec_id(__u64 cgroup_id, __u32 tgid)
{
  __u32 *exec_id_ptr;
  __u32 exec_id;

  if (!fb_has_active_sessions())
    return 0;

  exec_id_ptr = bpf_map_lookup_elem(&fb_exec_cgroups, &cgroup_id);
  if (exec_id_ptr) {
    exec_id = *exec_id_ptr;
    if (bpf_map_lookup_elem(&fb_active_execs, &exec_id) != 0)
      return exec_id;
    return 0;
  }

  exec_id_ptr = bpf_map_lookup_elem(&fb_exec_pids, &tgid);
  if (!exec_id_ptr)
    return 0;

  exec_id = *exec_id_ptr;
  if (bpf_map_lookup_elem(&fb_active_execs, &exec_id) == 0) {
    bpf_map_delete_elem(&fb_exec_pids, &tgid);
    return 0;
  }
  return exec_id;
}

static __always_inline void fb_record_drop(__u32 exec_id)
{
  __u64 *drops = bpf_map_lookup_elem(&fb_session_drops, &exec_id);
  if (drops) {
    __sync_fetch_and_add(drops, 1);
  } else {
    __u64 one = 1;
    bpf_map_update_elem(&fb_session_drops, &exec_id, &one, BPF_ANY);
  }
}

static __always_inline bool is_tracked_syscall(long syscall_nr)
{
  switch (syscall_nr) {
    case __NR_write:
    case __NR_pwrite64:
    case __NR_writev:
    case __NR_pwritev:
    case __NR_pwritev2:
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
    case __NR_creat:
    case __NR_truncate:
    case __NR_ftruncate:
    case __NR_rename:
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_unlink:
    case __NR_unlinkat:
    case __NR_mkdir:
    case __NR_mkdirat:
    case __NR_rmdir:
    case __NR_link:
    case __NR_linkat:
    case __NR_symlink:
    case __NR_symlinkat:
    case __NR_mknod:
    case __NR_mknodat:
    case __NR_chmod:
    case __NR_fchmod:
    case __NR_fchmodat:
    case __NR_chown:
    case __NR_fchown:
    case __NR_fchownat:
    case __NR_lchown:
    case __NR_setxattr:
    case __NR_lsetxattr:
    case __NR_fsetxattr:
    case __NR_removexattr:
    case __NR_lremovexattr:
    case __NR_fremovexattr:
      return true;
    default:
      return false;
  }
}

static __always_inline bool is_fb_rw_syscall(long syscall_nr)
{
  switch (syscall_nr) {
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
    case __NR_getdents64:
#ifdef __NR_getdents
    case __NR_getdents:
#endif
      return true;
    default:
      return false;
  }
}

static __always_inline __u64 open_flags_from_enter(long syscall_nr, unsigned long arg0, unsigned long arg1, unsigned long arg2)
{
  struct open_how_min how = {};

  (void)arg0;
  switch (syscall_nr) {
    case __NR_open:
      return (__u64)arg1;
    case __NR_openat:
      return (__u64)arg2;
    case __NR_openat2:
      bpf_probe_read_user(&how, sizeof(how), (const void *)arg2);
      return how.flags;
    case __NR_creat:
      return O_WRONLY | O_CREAT | O_TRUNC;
    default:
      return 0;
  }
}

static __always_inline __s32 fd_from_enter(long syscall_nr, unsigned long arg0)
{
  switch (syscall_nr) {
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
    case __NR_getdents64:
#ifdef __NR_getdents
    case __NR_getdents:
#endif
      return (__s32)arg0;
    default:
      return -1;
  }
}

static __always_inline __s32 dirfd_primary_from_enter(long syscall_nr, unsigned long arg0, unsigned long arg1)
{
  switch (syscall_nr) {
    case __NR_open:
    case __NR_creat:
    case __NR_truncate:
    case __NR_unlink:
    case __NR_mkdir:
    case __NR_rmdir:
    case __NR_mknod:
    case __NR_chmod:
    case __NR_chown:
    case __NR_lchown:
    case __NR_setxattr:
    case __NR_lsetxattr:
    case __NR_removexattr:
    case __NR_lremovexattr:
    case __NR_rename:
    case __NR_link:
    case __NR_symlink:
      return AT_FDCWD;
    case __NR_openat:
    case __NR_openat2:
    case __NR_unlinkat:
    case __NR_mkdirat:
    case __NR_mknodat:
    case __NR_fchmodat:
    case __NR_fchownat:
      return (__s32)arg0;
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_linkat:
      return (__s32)arg0;
    case __NR_symlinkat:
      return (__s32)arg1;
    default:
      return -1;
  }
}

static __always_inline __s32 dirfd_secondary_from_enter(long syscall_nr, unsigned long arg2)
{
  switch (syscall_nr) {
    case __NR_rename:
    case __NR_link:
    case __NR_symlink:
      return AT_FDCWD;
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_linkat:
      return (__s32)arg2;
    default:
      return -1;
  }
}

static __always_inline const void *primary_path_ptr(
  long syscall_nr,
  unsigned long arg0,
  unsigned long arg1
)
{
  switch (syscall_nr) {
    case __NR_open:
    case __NR_creat:
    case __NR_truncate:
    case __NR_unlink:
    case __NR_mkdir:
    case __NR_rmdir:
    case __NR_mknod:
    case __NR_chmod:
    case __NR_chown:
    case __NR_lchown:
    case __NR_setxattr:
    case __NR_lsetxattr:
    case __NR_removexattr:
    case __NR_lremovexattr:
      return (const void *)arg0;
    case __NR_openat:
    case __NR_openat2:
    case __NR_unlinkat:
    case __NR_mkdirat:
    case __NR_mknodat:
    case __NR_fchmodat:
    case __NR_fchownat:
      return (const void *)arg1;
    case __NR_rename:
    case __NR_link:
    case __NR_symlink:
      return (const void *)arg0;
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_linkat:
      return (const void *)arg1;
    case __NR_symlinkat:
      return (const void *)arg0;
    default:
      return NULL;
  }
}

static __always_inline const void *secondary_path_ptr(
  long syscall_nr,
  unsigned long arg1,
  unsigned long arg2,
  unsigned long arg3
)
{
  switch (syscall_nr) {
    case __NR_rename:
    case __NR_link:
      return (const void *)arg1;
    case __NR_symlink:
      return (const void *)arg1;
    case __NR_renameat:
    case __NR_renameat2:
    case __NR_linkat:
      return (const void *)arg3;
    case __NR_symlinkat:
      return (const void *)arg2;
    default:
      return NULL;
  }
}

static __always_inline void capture_user_string(char *output, const void *ptr)
{
  if (!ptr)
    return;
  bpf_probe_read_user_str(output, PATH_LEN, ptr);
}

static __always_inline bool should_emit_dirty(const struct pending_op *pending, long ret)
{
  __u64 mutating_open_flags_mask = O_CREAT | O_TRUNC;
#ifdef O_TMPFILE
  mutating_open_flags_mask |= O_TMPFILE;
#endif

  if (ret < 0)
    return false;

  switch (pending->syscall_nr) {
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
    case __NR_creat:
      return (pending->flags & mutating_open_flags_mask) != 0;
    case __NR_write:
    case __NR_pwrite64:
    case __NR_writev:
    case __NR_pwritev:
    case __NR_pwritev2:
      return pending->fd != 1 && pending->fd != 2;
    case __NR_getdents64:
#ifdef __NR_getdents
    case __NR_getdents:
#endif
      return false;
    default:
      return true;
  }
}

static __always_inline bool should_emit_fb_rw(const struct pending_op *pending, long ret)
{
  switch (pending->syscall_nr) {
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
      return ret >= 0;
    case __NR_getdents64:
#ifdef __NR_getdents
    case __NR_getdents:
#endif
      return ret > 0;
    default:
      return false;
  }
}

static __always_inline bool is_open_syscall(__u32 syscall_nr)
{
  switch (syscall_nr) {
    case __NR_open:
    case __NR_openat:
    case __NR_openat2:
    case __NR_creat:
      return true;
    default:
      return false;
  }
}

SEC("tracepoint/sched/sched_process_fork")
int handle_sched_process_fork(struct trace_event_raw_sched_process_fork_min *ctx)
{
  __u32 parent_pid;
  __u32 child_pid;
  __u64 cgroup_id;
  __u32 exec_id;

  if (!fb_has_active_sessions())
    return 0;

  parent_pid = (__u32)ctx->parent_pid;
  child_pid = (__u32)ctx->child_pid;
  if (child_pid == 0 || child_pid == parent_pid)
    return 0;

  cgroup_id = bpf_get_current_cgroup_id();
  exec_id = fb_lookup_exec_id(cgroup_id, parent_pid);
  if (exec_id == 0)
    return 0;

  bpf_map_update_elem(&fb_exec_pids, &child_pid, &exec_id, BPF_ANY);
  return 0;
}

SEC("tracepoint/raw_syscalls/sys_enter")
int handle_sys_enter(struct trace_event_raw_sys_enter *ctx)
{
  __u64 cgroup_id = bpf_get_current_cgroup_id();
  __u64 pid_tgid = bpf_get_current_pid_tgid();
  __u32 tid = (__u32)pid_tgid;
  __u32 tgid = (__u32)(pid_tgid >> 32);
  bool dirty_tracked = is_registered_cgroup(cgroup_id);
  __u32 exec_id = 0;
  bool want_dirty = false;
  bool want_fb = false;
  struct pending_op pending = {};
  unsigned long arg0 = ctx->args[0];
  unsigned long arg1 = ctx->args[1];
  unsigned long arg2 = ctx->args[2];
  unsigned long arg3 = ctx->args[3];

  if (is_ignored_pid(tgid))
    return 0;

  if (fb_has_active_sessions())
    exec_id = fb_lookup_exec_id(cgroup_id, tgid);

  if (!dirty_tracked && exec_id == 0)
    return 0;

  if (dirty_tracked && is_tracked_syscall(ctx->id))
    want_dirty = true;
  if (exec_id != 0 && is_fb_rw_syscall(ctx->id))
    want_fb = true;

  if (!want_dirty && !want_fb)
    return 0;

  pending.syscall_nr = (__u32)ctx->id;
  pending.fd = fd_from_enter(ctx->id, arg0);
  pending.dirfd_primary = dirfd_primary_from_enter(ctx->id, arg0, arg1);
  pending.dirfd_secondary = dirfd_secondary_from_enter(ctx->id, arg2);
  pending.flags = open_flags_from_enter(ctx->id, arg0, arg1, arg2);
  pending.exec_id = want_fb ? exec_id : 0;
  pending.dirty_tracked = want_dirty ? 1U : 0U;
  capture_user_string(pending.path, primary_path_ptr(ctx->id, arg0, arg1));
  capture_user_string(pending.path_secondary, secondary_path_ptr(ctx->id, arg1, arg2, arg3));
  bpf_map_update_elem(&pending_ops, &tid, &pending, BPF_ANY);
  return 0;
}

SEC("tracepoint/raw_syscalls/sys_exit")
int handle_sys_exit(struct trace_event_raw_sys_exit *ctx)
{
  __u64 pid_tgid = bpf_get_current_pid_tgid();
  __u32 tid = (__u32)pid_tgid;
  struct pending_op *pending;
  struct fs_event *event;
  __u64 cgroup_id;
  bool emit_dirty = false;
  bool emit_fb = false;
  __u32 fb_kind;

  pending = bpf_map_lookup_elem(&pending_ops, &tid);
  if (!pending)
    return 0;

  if ((__u32)ctx->id != pending->syscall_nr) {
    bpf_map_delete_elem(&pending_ops, &tid);
    return 0;
  }

  cgroup_id = bpf_get_current_cgroup_id();
  if (pending->dirty_tracked && is_registered_cgroup(cgroup_id) && should_emit_dirty(pending, ctx->ret))
    emit_dirty = true;
  if (pending->exec_id != 0 && should_emit_fb_rw(pending, ctx->ret))
    emit_fb = true;

  if (!emit_dirty && !emit_fb) {
    bpf_map_delete_elem(&pending_ops, &tid);
    return 0;
  }

  event = bpf_ringbuf_reserve(&events, sizeof(*event), 0);
  if (!event) {
    if (emit_fb && pending->exec_id != 0)
      fb_record_drop(pending->exec_id);
    bpf_map_delete_elem(&pending_ops, &tid);
    return 0;
  }

  if (emit_dirty && emit_fb)
    fb_kind = FB_KIND_BOTH;
  else if (emit_fb)
    fb_kind = FB_KIND_RW_ONLY;
  else
    fb_kind = FB_KIND_DIRTY_ONLY;

  event->cgroup_id = cgroup_id;
  event->ts_ns = bpf_ktime_get_ns();
  event->syscall_nr = pending->syscall_nr;
  event->pid = (__u32)(pid_tgid >> 32);
  event->fd = is_open_syscall(pending->syscall_nr) ? (__s32)ctx->ret : pending->fd;
  event->dirfd_primary = pending->dirfd_primary;
  event->dirfd_secondary = pending->dirfd_secondary;
  event->flags = pending->flags;
  event->exec_id = emit_fb ? pending->exec_id : 0;
  event->fb_kind = fb_kind;
  __builtin_memcpy(event->path, pending->path, sizeof(event->path));
  __builtin_memcpy(event->path_secondary, pending->path_secondary, sizeof(event->path_secondary));
  bpf_ringbuf_submit(event, 0);
  bpf_map_delete_elem(&pending_ops, &tid);
  return 0;
}
