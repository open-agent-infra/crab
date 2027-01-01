#include "vfs_core_types.h"
#include "vfs_rw_shared.h"

#include <linux/bpf.h>
#include <stdbool.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char LICENSE[] SEC("license") = "Dual BSD/GPL";

#define MAX_DENTRY_DEPTH 32

struct vfs_pending_ns_op {
  __u32 exec_id;
  __u16 ev_type;
  __u16 ev_flags;
  __u32 s_dev;
  __u32 nlink;
  __u64 ino;
  __u64 ino2;
  char path[VFS_PATH_LEN];
  char path2[VFS_PATH_LEN];
};

struct vfs_scratch {
  struct vfs_pending_ns_op pending;
  char walk_buf[1024];
};

struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, __u32);
} vfs_active_count SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u8);
} vfs_active_execs SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u64);
  __type(value, struct vfs_exec_cfg);
} vfs_exec_cgroups SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_LRU_HASH);
  __uint(max_entries, 65536);
  __type(key, __u32);
  __type(value, struct vfs_exec_cfg);
} vfs_exec_pids SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 65536);
  __type(key, __u32);
  __type(value, __u8);
} vfs_ignored_pids SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_LRU_HASH);
  __uint(max_entries, 131072);
  __type(key, struct vfs_dedup_key);
  __type(value, __u8);
} vfs_inode_dedup SEC(".maps");

/* Non-LRU hash map so pending namespace operations are never silently evicted;
 * insertion failure explicitly increments vfs_session_uncertain. */
struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 16384);
  __type(key, __u64);
  __type(value, struct vfs_pending_ns_op);
} vfs_pending_ns SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, struct vfs_scratch);
} vfs_scratch_heap SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u64);
} vfs_session_drops SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u64);
} vfs_session_uncertain SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 4096);
  __type(key, __u32);
  __type(value, __u64);
} vfs_session_submitted SEC(".maps");

/* Non-LRU hash map so active faccessat markers are never silently evicted;
 * on_do_faccessat_exit unconditionally deletes the entry, and map-full
 * insertion failure explicitly increments vfs_session_uncertain. */
struct {
  __uint(type, BPF_MAP_TYPE_HASH);
  __uint(max_entries, 16384);
  __type(key, __u64);
  __type(value, __u8);
} vfs_in_faccessat SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_RINGBUF);
  __uint(max_entries, 1 << 24);
} vfs_events SEC(".maps");

static __always_inline bool has_active_sessions(void)
{
  __u32 zero = 0;
  __u32 *count = bpf_map_lookup_elem(&vfs_active_count, &zero);
  return count != NULL && *count != 0;
}

static __always_inline struct vfs_exec_cfg *lookup_active_exec(void)
{
  __u64 pid_tgid;
  __u32 tgid;
  __u64 cgroup_id;
  struct vfs_exec_cfg *cfg;
  __u32 exec_id;

  if (!has_active_sessions())
    return NULL;

  pid_tgid = bpf_get_current_pid_tgid();
  tgid = (__u32)(pid_tgid >> 32);

  if (bpf_map_lookup_elem(&vfs_ignored_pids, &tgid) != NULL)
    return NULL;

  cgroup_id = bpf_get_current_cgroup_id();
  cfg = bpf_map_lookup_elem(&vfs_exec_cgroups, &cgroup_id);
  if (cfg) {
    exec_id = cfg->exec_id;
    if (bpf_map_lookup_elem(&vfs_active_execs, &exec_id) != NULL)
      return cfg;
    return NULL;
  }

  cfg = bpf_map_lookup_elem(&vfs_exec_pids, &tgid);
  if (!cfg)
    return NULL;

  exec_id = cfg->exec_id;
  if (bpf_map_lookup_elem(&vfs_active_execs, &exec_id) == NULL) {
    bpf_map_delete_elem(&vfs_exec_pids, &tgid);
    return NULL;
  }
  return cfg;
}

static __always_inline bool s_dev_matches(const struct vfs_exec_cfg *cfg, __u32 s_dev)
{
  if (s_dev == 0)
    return false;
  if (cfg->workspace_s_dev != 0 && s_dev == cfg->workspace_s_dev)
    return true;
  if (cfg->rootfs_s_dev != 0 && s_dev == cfg->rootfs_s_dev)
    return true;
  return false;
}

static __always_inline void record_drop(__u32 exec_id)
{
  __u64 *drops = bpf_map_lookup_elem(&vfs_session_drops, &exec_id);
  if (drops) {
    __sync_fetch_and_add(drops, 1);
  } else {
    __u64 one = 1;
    bpf_map_update_elem(&vfs_session_drops, &exec_id, &one, BPF_ANY);
  }
}

static __always_inline void record_uncertain(__u32 exec_id)
{
  __u64 *unc = bpf_map_lookup_elem(&vfs_session_uncertain, &exec_id);
  if (unc) {
    __sync_fetch_and_add(unc, 1);
  } else {
    __u64 one = 1;
    bpf_map_update_elem(&vfs_session_uncertain, &exec_id, &one, BPF_ANY);
  }
}

static __always_inline void submit_vfs_event(__u32 exec_id, void *ev)
{
  __u64 *cnt = bpf_map_lookup_elem(&vfs_session_submitted, &exec_id);
  if (cnt) {
    __sync_fetch_and_add(cnt, 1);
  } else {
    __u64 one = 1;
    bpf_map_update_elem(&vfs_session_submitted, &exec_id, &one, BPF_ANY);
  }
  bpf_ringbuf_submit(ev, 0);
}

static __always_inline bool dedup_is_set(__u32 exec_id, __u32 s_dev, __u64 ino, __u32 mask)
{
  struct vfs_dedup_key key = {
    .exec_id = exec_id,
    .s_dev = s_dev,
    .ino = ino,
    .mask = mask,
    .pad = 0,
  };
  __u8 *v = bpf_map_lookup_elem(&vfs_inode_dedup, &key);
  return v != NULL && *v != 0;
}

static __always_inline void dedup_mark(__u32 exec_id, __u32 s_dev, __u64 ino, __u32 mask)
{
  struct vfs_dedup_key key = {
    .exec_id = exec_id,
    .s_dev = s_dev,
    .ino = ino,
    .mask = mask,
    .pad = 0,
  };
  __u8 one = 1;
  bpf_map_update_elem(&vfs_inode_dedup, &key, &one, BPF_ANY);
}

static __always_inline void dedup_clear_inode(__u32 exec_id, __u32 s_dev, __u64 ino)
{
  struct vfs_dedup_key key = {
    .exec_id = exec_id,
    .s_dev = s_dev,
    .ino = ino,
    .mask = 0,
    .pad = 0,
  };
  key.mask = VFS_DEDUP_PATH_KNOWN;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
  key.mask = VFS_DEDUP_READ;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
  key.mask = VFS_DEDUP_WRITE;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
  key.mask = VFS_DEDUP_DIR_OPEN;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
  key.mask = VFS_DEDUP_DIR_SCAN;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
  key.mask = VFS_DEDUP_TMP_SKIP;
  bpf_map_delete_elem(&vfs_inode_dedup, &key);
}

static __always_inline bool path_is_tmp_prefix(const char *p)
{
  if (p[0] != '/')
    return false;
  if (p[1] == 't' && p[2] == 'm' && p[3] == 'p' && (p[4] == '/' || p[4] == '\0'))
    return true;
  if (p[1] == 'v' && p[2] == 'a' && p[3] == 'r' && p[4] == '/' &&
      p[5] == 't' && p[6] == 'm' && p[7] == 'p' && (p[8] == '/' || p[8] == '\0'))
    return true;
  return false;
}

static __always_inline bool path_is_ro_sys_noise(const char *p)
{
  if (p[0] != '/')
    return false;
  if (p[1] == 'u' && p[2] == 's' && p[3] == 'r' && p[4] == '/')
    return true;
  if (p[1] == 'l' && p[2] == 'i' && p[3] == 'b' &&
      (p[4] == '/' || (p[4] == '6' && p[5] == '4' && p[6] == '/') ||
       (p[4] == '3' && p[5] == '2' && p[6] == '/')))
    return true;
  if (p[1] == 'b' && p[2] == 'i' && p[3] == 'n' && p[4] == '/')
    return true;
  if (p[1] == 's' && p[2] == 'b' && p[3] == 'i' && p[4] == 'n' && p[5] == '/')
    return true;
  return false;
}

static __always_inline bool path_is_pseudo_fs_noise(const char *p)
{
  if (p[0] != '/')
    return false;
  if (p[1] == 's' && p[2] == 'y' && p[3] == 's' && (p[4] == '/' || p[4] == '\0'))
    return true;
  if (p[1] == 'd' && p[2] == 'e' && p[3] == 'v' && (p[4] == '/' || p[4] == '\0'))
    return true;
  if (p[1] == 'r' && p[2] == 'u' && p[3] == 'n' && (p[4] == '/' || p[4] == '\0'))
    return true;
  if (p[1] == 'v' && p[2] == 'a' && p[3] == 'r' && p[4] == '/' &&
      p[5] == 'r' && p[6] == 'u' && p[7] == 'n' && (p[8] == '/' || p[8] == '\0'))
    return true;
  return false;
}

static __always_inline bool path_is_proc_prefix(const char *p)
{
  return p[0] == '/' && p[1] == 'p' && p[2] == 'r' && p[3] == 'o' && p[4] == 'c' &&
         (p[5] == '/' || p[5] == '\0');
}

static __always_inline bool dentry_is_unhashed(struct dentry *d)
{
  if (!d)
    return false;
  if (BPF_CORE_READ(d, d_parent) == d)
    return false;
  return BPF_CORE_READ(d, d_hash.pprev) == NULL;
}

static __always_inline bool path_has_proc_magic_seg(const char *p)
{
  for (int i = 4; i < 64; i++) {
    char c = p[i];
    if (c == '\0')
      return false;
    if (c == '/') {
      if (p[i + 1] == 'f' && p[i + 2] == 'd' && (p[i + 3] == '/' || p[i + 3] == '\0'))
        return true;
      if (p[i + 1] == 'c' && p[i + 2] == 'w' && p[i + 3] == 'd' && (p[i + 4] == '/' || p[i + 4] == '\0'))
        return true;
      if (p[i + 1] == 'e' && p[i + 2] == 'x' && p[i + 3] == 'e' && (p[i + 4] == '/' || p[i + 4] == '\0'))
        return true;
      if (p[i + 1] == 'r' && p[i + 2] == 'o' && p[i + 3] == 'o' && p[i + 4] == 't' &&
          (p[i + 5] == '/' || p[i + 5] == '\0'))
        return true;
      if (p[i + 1] == 'm' && p[i + 2] == 'a' && p[i + 3] == 'p' && p[i + 4] == '_' &&
          p[i + 5] == 'f' && p[i + 6] == 'i' && p[i + 7] == 'l' && p[i + 8] == 'e' &&
          p[i + 9] == 's' && (p[i + 10] == '/' || p[i + 10] == '\0'))
        return true;
    }
  }
  return false;
}

static __always_inline bool rel_has_proc_magic_seg(const char *p)
{
  if (p[0] == 'f' && p[1] == 'd' && (p[2] == '/' || p[2] == '\0'))
    return true;
  if (p[0] == 'c' && p[1] == 'w' && p[2] == 'd' && (p[3] == '/' || p[3] == '\0'))
    return true;
  if (p[0] == 'e' && p[1] == 'x' && p[2] == 'e' && (p[3] == '/' || p[3] == '\0'))
    return true;
  if (p[0] == 'r' && p[1] == 'o' && p[2] == 'o' && p[3] == 't' && (p[4] == '/' || p[4] == '\0'))
    return true;
  if (p[0] == 'm' && p[1] == 'a' && p[2] == 'p' && p[3] == '_' &&
      p[4] == 'f' && p[5] == 'i' && p[6] == 'l' && p[7] == 'e' &&
      p[8] == 's' && (p[9] == '/' || p[9] == '\0'))
    return true;
  for (int i = 0; i < 64; i++) {
    char c = p[i];
    if (c == '\0')
      return false;
    if (c == '/') {
      if (p[i + 1] == 'f' && p[i + 2] == 'd' && (p[i + 3] == '/' || p[i + 3] == '\0'))
        return true;
      if (p[i + 1] == 'c' && p[i + 2] == 'w' && p[i + 3] == 'd' && (p[i + 4] == '/' || p[i + 4] == '\0'))
        return true;
      if (p[i + 1] == 'e' && p[i + 2] == 'x' && p[i + 3] == 'e' && (p[i + 4] == '/' || p[i + 4] == '\0'))
        return true;
      if (p[i + 1] == 'r' && p[i + 2] == 'o' && p[i + 3] == 'o' && p[i + 4] == 't' &&
          (p[i + 5] == '/' || p[i + 5] == '\0'))
        return true;
      if (p[i + 1] == 'm' && p[i + 2] == 'a' && p[i + 3] == 'p' && p[i + 4] == '_' &&
          p[i + 5] == 'f' && p[i + 6] == 'i' && p[i + 7] == 'l' && p[i + 8] == 'e' &&
          p[i + 9] == 's' && (p[i + 10] == '/' || p[i + 10] == '\0'))
        return true;
    }
  }
  return false;
}

static __always_inline bool dentry_has_proc_magic_seg(struct dentry *d)
{
  char seg[12];
  for (int i = 0; i < 8; i++) {
    struct dentry *parent;
    __u32 len;
    const unsigned char *name;
    if (!d)
      return false;
    parent = BPF_CORE_READ(d, d_parent);
    if (!parent || parent == d)
      return false;
    len = BPF_CORE_READ(d, d_name.len);
    name = BPF_CORE_READ(d, d_name.name);
    if (name && (len == 2 || len == 3 || len == 4 || len == 9)) {
      __builtin_memset(seg, 0, sizeof(seg));
      if (bpf_probe_read_kernel(seg, len, name) == 0) {
        if (len == 2 && seg[0] == 'f' && seg[1] == 'd')
          return true;
        if (len == 3 && seg[0] == 'c' && seg[1] == 'w' && seg[2] == 'd')
          return true;
        if (len == 3 && seg[0] == 'e' && seg[1] == 'x' && seg[2] == 'e')
          return true;
        if (len == 4 && seg[0] == 'r' && seg[1] == 'o' && seg[2] == 'o' && seg[3] == 't')
          return true;
        if (len == 9 && seg[0] == 'm' && seg[1] == 'a' && seg[2] == 'p' && seg[3] == '_' &&
            seg[4] == 'f' && seg[5] == 'i' && seg[6] == 'l' && seg[7] == 'e' && seg[8] == 's')
          return true;
      }
    }
    d = parent;
  }
  return true;
}

static __always_inline bool rel_has_dotdot(const char *p)
{
  if (p[0] == '.' && p[1] == '.' && (p[2] == '/' || p[2] == '\0'))
    return true;
  for (int i = 0; i < 128; i++) {
    char c = p[i];
    if (c == '\0')
      return false;
    if (c == '/' && p[i + 1] == '.' && p[i + 2] == '.' &&
        (p[i + 3] == '/' || p[i + 3] == '\0'))
      return true;
  }
  return true;
}

static __always_inline bool emit_inode_event(
  __u32 exec_id,
  __u16 ev_type,
  __u16 ev_flags,
  __u32 s_dev,
  __u64 ino,
  __u32 nlink
)
{
  struct vfs_rw_hdr *ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(exec_id);
    return false;
  }
  ev->exec_id = exec_id;
  ev->ev_type = ev_type;
  ev->ev_flags = ev_flags;
  ev->s_dev = s_dev;
  ev->nlink = nlink;
  ev->ino = ino;
  submit_vfs_event(exec_id, ev);
  return true;
}

static __always_inline bool is_ws_bind_root(
  const struct vfs_exec_cfg *cfg,
  __u32 s_dev,
  struct dentry *d
)
{
  struct inode *di;
  if (cfg->workspace_root_ino == 0 || cfg->workspace_s_dev == 0)
    return false;
  if (cfg->workspace_s_dev == cfg->rootfs_s_dev || s_dev != cfg->workspace_s_dev)
    return false;
  di = BPF_CORE_READ(d, d_inode);
  if (!di)
    return false;
  return (__u64)BPF_CORE_READ(di, i_ino) == cfg->workspace_root_ino;
}

static __always_inline bool dentry_to_path(
  const struct vfs_exec_cfg *cfg,
  __u32 s_dev,
  struct dentry *target,
  struct vfs_scratch *scratch,
  char *out_buf,
  __u16 *out_flags
)
{
  struct task_struct *task = (struct task_struct *)bpf_get_current_task_btf();
  struct dentry *root_dentry = BPF_CORE_READ(task, fs, root.dentry);
  struct dentry *d = target;
  __u32 pos = 511;
  bool reached = false;
  bool ws_rel = false;

  out_buf[0] = '\0';
  if (!d)
    return false;

  scratch->walk_buf[511] = '\0';

  for (int i = 0; i < MAX_DENTRY_DEPTH; i++) {
    struct dentry *parent;
    __u32 len;
    const unsigned char *name;

    if (!d)
      break;
    if (d == root_dentry) {
      reached = true;
      break;
    }
    if (is_ws_bind_root(cfg, s_dev, d)) {
      reached = true;
      ws_rel = true;
      break;
    }

    parent = BPF_CORE_READ(d, d_parent);
    if (!parent || parent == d)
      break;

    len = BPF_CORE_READ(d, d_name.len);
    name = BPF_CORE_READ(d, d_name.name);
    if (len == 0 || !name || len > 255)
      break;
    if (pos < len + 1)
      break;

    pos -= (len + 1);
    scratch->walk_buf[pos & 0x1ff] = '/';
    {
      __u32 name_off = (pos + 1) & 0x1ff;
      __u32 copy_len = len;
      asm volatile("" : "+r"(copy_len));
      copy_len &= 0xff;
      if (copy_len == 0 || name_off + copy_len > 511)
        return false;
      if (bpf_probe_read_kernel(&scratch->walk_buf[name_off], copy_len, name) != 0)
        return false;
    }
    d = parent;
  }

  if (!reached && d) {
    if (d == root_dentry) {
      reached = true;
    } else if (is_ws_bind_root(cfg, s_dev, d)) {
      reached = true;
      ws_rel = true;
    }
  }

  if (!reached)
    return false;

  if (ws_rel && out_flags)
    *out_flags |= VFS_FL_WORKSPACE_REL;

  if (pos == 511) {
    out_buf[0] = '/';
    out_buf[1] = '\0';
    return true;
  }
  if (bpf_probe_read_kernel_str(out_buf, VFS_PATH_LEN, &scratch->walk_buf[pos & 0x1ff]) <= 0)
    return false;
  return true;
}

SEC("tp_btf/sched_process_fork")
int BPF_PROG(on_sched_process_fork, struct task_struct *parent, struct task_struct *child)
{
  __u32 parent_tgid;
  __u32 child_tgid;
  __u64 cgroup_id;
  struct vfs_exec_cfg *cfg;
  struct vfs_exec_cfg copy;
  __u32 exec_id;

  if (!has_active_sessions())
    return 0;

  parent_tgid = (__u32)BPF_CORE_READ(parent, tgid);
  child_tgid = (__u32)BPF_CORE_READ(child, tgid);
  if (child_tgid == 0 || child_tgid == parent_tgid)
    return 0;

  cgroup_id = bpf_get_current_cgroup_id();
  cfg = bpf_map_lookup_elem(&vfs_exec_cgroups, &cgroup_id);
  if (!cfg)
    cfg = bpf_map_lookup_elem(&vfs_exec_pids, &parent_tgid);
  if (!cfg)
    return 0;

  exec_id = cfg->exec_id;
  if (bpf_map_lookup_elem(&vfs_active_execs, &exec_id) == NULL)
    return 0;

  copy = *cfg;
  if (bpf_map_update_elem(&vfs_exec_pids, &child_tgid, &copy, BPF_ANY) != 0)
    record_uncertain(exec_id);
  return 0;
}

SEC("fexit/security_file_open")
int BPF_PROG(on_security_file_open, struct file *file, int ret)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
  __u16 mode;
  __u64 ino;
  __u32 exec_id;

  if (ret != 0 || !file)
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  inode = BPF_CORE_READ(file, f_inode);
  if (!inode)
    return 0;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  mode = BPF_CORE_READ(inode, i_mode);
  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  exec_id = cfg->exec_id;

  if (CRAB_S_ISDIR(mode)) {
    struct vfs_rw_path_event *ev;
    long dret;
    if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_DIR_OPEN))
      return 0;

    ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
    if (!ev) {
      record_drop(exec_id);
      return 0;
    }
    ev->hdr.exec_id = exec_id;
    ev->hdr.ev_type = VFS_EV_DIR_OPEN;
    ev->hdr.ev_flags = dentry_is_unhashed(BPF_CORE_READ(file, f_path.dentry)) ? VFS_FL_UNHASHED : 0;
    ev->hdr.s_dev = s_dev;
    ev->hdr.nlink = 0;
    ev->hdr.ino = ino;
    ev->path[0] = '\0';
    dret = bpf_d_path(&file->f_path, ev->path, VFS_PATH_LEN);
    if (dret < 0) {
      bpf_ringbuf_discard(ev, 0);
      record_uncertain(exec_id);
      return 0;
    }
    if (((cfg->cfg_flags & VFS_CFG_SKIP_RO_SYS) != 0 && path_is_ro_sys_noise(ev->path)) ||
        ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 && path_is_tmp_prefix(ev->path))) {
      bpf_ringbuf_discard(ev, 0);
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_DIR_OPEN);
      return 0;
    }
    /* Publish OPEN to ringbuf BEFORE marking dedup so concurrent iterate_dir
     * events on other CPUs never arrive ahead of the inode-path binding. */
    submit_vfs_event(exec_id, ev);
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_DIR_OPEN);
    return 0;
  }

  if (!CRAB_S_ISREG(mode) && !CRAB_S_ISLNK(mode))
    return 0;

  {
    __u32 f_mode = BPF_CORE_READ(file, f_mode);
    __u32 f_flags = BPF_CORE_READ(file, f_flags);
    __u32 nlink = (__u32)BPF_CORE_READ(inode, __i_nlink);
    bool created = (f_mode & CRAB_FMODE_CREATED) != 0;
    bool trunc = (f_flags & O_TRUNC) != 0;
    bool readable = (f_mode & CRAB_FMODE_READ) != 0;
    bool writable_fd = (f_mode & CRAB_FMODE_WRITE) != 0;
    __u16 ev_flags = 0;
    struct vfs_rw_path_event *ev;
    long dret;

    if (created)
      ev_flags |= VFS_FL_CREATED | VFS_FL_WRITE;
    if (trunc)
      ev_flags |= VFS_FL_TRUNC | VFS_FL_TRUNC_ZERO | VFS_FL_WRITE;
    if (writable_fd)
      ev_flags |= VFS_FL_WRITABLE_FD;
    if (readable && !created && !trunc)
      ev_flags |= VFS_FL_READ;

    /* Never dedup opens on multiply-linked inodes so distinct hardlink
     * aliases opened within the same exec are all recorded and bound. */
    if (!created && !trunc && nlink <= 1) {
      bool path_known = dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_PATH_KNOWN);
      bool read_known = dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_READ);
      if (path_known) {
        if ((ev_flags & VFS_FL_READ) == 0 || read_known)
          return 0;
      } else if (!writable_fd && read_known) {
        return 0;
      }
    }

    ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
    if (!ev) {
      record_drop(exec_id);
      return 0;
    }
    ev->hdr.exec_id = exec_id;
    ev->hdr.ev_type = VFS_EV_FILE_OPEN;
    ev->hdr.ev_flags = ev_flags |
      (dentry_is_unhashed(BPF_CORE_READ(file, f_path.dentry)) ? VFS_FL_UNHASHED : 0);
    ev->hdr.s_dev = s_dev;
    ev->hdr.nlink = nlink;
    ev->hdr.ino = ino;
    ev->path[0] = '\0';
    dret = bpf_d_path(&file->f_path, ev->path, VFS_PATH_LEN);
    if (dret < 0) {
      bpf_ringbuf_discard(ev, 0);
      record_uncertain(exec_id);
      return 0;
    }
    if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 && path_is_tmp_prefix(ev->path)) {
      bpf_ringbuf_discard(ev, 0);
      if (nlink <= 1) {
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP);
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_PATH_KNOWN);
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_WRITE);
      }
      return 0;
    }
    if (!writable_fd && !created && !trunc &&
        (cfg->cfg_flags & VFS_CFG_SKIP_RO_SYS) != 0 &&
        path_is_ro_sys_noise(ev->path)) {
      bpf_ringbuf_discard(ev, 0);
      if (nlink <= 1)
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
      return 0;
    }
    /* Submit OPEN record BEFORE marking dedup so concurrent writers cannot
     * skip path binding or arrive before OPEN commits. */
    submit_vfs_event(exec_id, ev);
    if (nlink <= 1) {
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_PATH_KNOWN);
      if (ev_flags & VFS_FL_READ)
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
    }
    if (created || trunc)
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_WRITE);
  }
  return 0;
}

SEC("fexit/iterate_dir")
int BPF_PROG(on_iterate_dir, struct file *file, struct dir_context *dir_ctx, int ret)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
  __u64 ino;
  __u32 exec_id;

  (void)dir_ctx;
  if (ret < 0 || !file)
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  inode = BPF_CORE_READ(file, f_inode);
  if (!inode)
    return 0;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  exec_id = cfg->exec_id;
  if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_DIR_SCAN))
    return 0;
  if (emit_inode_event(exec_id, VFS_EV_DIR_SCAN, 0, s_dev, ino, 0))
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_DIR_SCAN);
  return 0;
}

static __always_inline void emit_dentry_meta_read(struct dentry *dentry, bool allow_symlink_only)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
  __u16 mode;
  __u64 ino;
  __u32 exec_id;
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  struct vfs_rw_path_event *ev;
  __u16 ev_flags = VFS_FL_READ;

  if (!dentry || !has_active_sessions())
    return;

  cfg = lookup_active_exec();
  if (!cfg)
    return;

  inode = BPF_CORE_READ(dentry, d_inode);
  if (!inode)
    return;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return;

  mode = BPF_CORE_READ(inode, i_mode);
  if (allow_symlink_only) {
    if (!CRAB_S_ISLNK(mode))
      return;
  } else {
    if (!CRAB_S_ISREG(mode) && !CRAB_S_ISLNK(mode) && !CRAB_S_ISDIR(mode))
      return;
  }

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  exec_id = cfg->exec_id;
  {
    __u32 nlink = (__u32)BPF_CORE_READ(inode, __i_nlink);
    if (nlink <= 1) {
      if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_READ))
        return;
      if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP))
        return;
    }

    scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
    if (!scratch) {
      record_uncertain(exec_id);
      return;
    }

    if (!dentry_to_path(cfg, s_dev, dentry, scratch, scratch->pending.path, &ev_flags)) {
      record_uncertain(exec_id);
      return;
    }
    if ((ev_flags & VFS_FL_WORKSPACE_REL) == 0) {
      if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 && path_is_tmp_prefix(scratch->pending.path)) {
        if (nlink <= 1)
          dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
        return;
      }
      if ((cfg->cfg_flags & VFS_CFG_SKIP_RO_SYS) != 0 && path_is_ro_sys_noise(scratch->pending.path)) {
        if (nlink <= 1)
          dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
        return;
      }
    }

    ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
    if (!ev) {
      record_drop(exec_id);
      return;
    }
    ev->hdr.exec_id = exec_id;
    ev->hdr.ev_type = VFS_EV_META_READ;
    ev->hdr.ev_flags = ev_flags;
    ev->hdr.s_dev = s_dev;
    ev->hdr.nlink = nlink;
    ev->hdr.ino = ino;
    __builtin_memcpy(ev->path, scratch->pending.path, VFS_PATH_LEN);
    submit_vfs_event(exec_id, ev);
    if (nlink <= 1)
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
  }
}

/* Hook security_inode_getattr rather than vfs_getattr because Linux 6.8 inlines
 * vfs_getattr into vfs_statx / vfs_statx_fd, which directly calls
 * security_inode_getattr(const struct path *path) + vfs_getattr_nosec.
 * security_inode_getattr is also in btf_allowlist_d_path. */
SEC("fexit/security_inode_getattr")
int BPF_PROG(
  on_security_inode_getattr,
  const struct path *path,
  int ret
)
{
  struct vfs_exec_cfg *cfg;
  struct dentry *dentry;
  struct inode *inode;
  __u32 s_dev;
  __u16 mode;
  __u64 ino;
  __u32 exec_id;
  struct vfs_rw_path_event *ev;
  long dret;

  if (ret != 0 || !path || !has_active_sessions())
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  dentry = BPF_CORE_READ(path, dentry);
  inode = dentry ? BPF_CORE_READ(dentry, d_inode) : NULL;
  if (!inode)
    return 0;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  mode = BPF_CORE_READ(inode, i_mode);
  if (!CRAB_S_ISREG(mode) && !CRAB_S_ISLNK(mode) && !CRAB_S_ISDIR(mode))
    return 0;

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  exec_id = cfg->exec_id;
  {
    __u32 nlink = (__u32)BPF_CORE_READ(inode, __i_nlink);
    if (nlink <= 1) {
      if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_READ))
        return 0;
      if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP))
        return 0;
    }

    ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
    if (!ev) {
      record_drop(exec_id);
      return 0;
    }
    ev->hdr.exec_id = exec_id;
    ev->hdr.ev_type = VFS_EV_META_READ;
    ev->hdr.ev_flags = VFS_FL_READ | (dentry_is_unhashed(dentry) ? VFS_FL_UNHASHED : 0);
    ev->hdr.s_dev = s_dev;
    ev->hdr.nlink = nlink;
    ev->hdr.ino = ino;
    ev->path[0] = '\0';
    dret = bpf_d_path((struct path *)path, ev->path, VFS_PATH_LEN);
    if (dret < 0) {
      bpf_ringbuf_discard(ev, 0);
      record_uncertain(exec_id);
      return 0;
    }
    if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 && path_is_tmp_prefix(ev->path)) {
      bpf_ringbuf_discard(ev, 0);
      if (nlink <= 1)
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
      return 0;
    }
    if ((cfg->cfg_flags & VFS_CFG_SKIP_RO_SYS) != 0 && path_is_ro_sys_noise(ev->path)) {
      bpf_ringbuf_discard(ev, 0);
      if (nlink <= 1)
        dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
      return 0;
    }
    submit_vfs_event(exec_id, ev);
    if (nlink <= 1)
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
  }
  return 0;
}

SEC("fexit/security_inode_follow_link")
int BPF_PROG(
  on_security_inode_follow_link,
  struct dentry *dentry,
  struct inode *inode,
  bool rcu,
  int ret
)
{
  (void)inode;
  (void)rcu;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_meta_read(dentry, true);
  return 0;
}

SEC("fexit/security_inode_readlink")
int BPF_PROG(on_security_inode_readlink, struct dentry *dentry, int ret)
{
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_meta_read(dentry, true);
  return 0;
}

SEC("fentry/do_faccessat")
int BPF_PROG(on_do_faccessat_enter, int dfd, const char *filename, int mode, int flags)
{
  struct vfs_exec_cfg *cfg;
  __u64 pt;
  __u8 one = 1;

  (void)dfd;
  (void)filename;
  (void)mode;
  (void)flags;
  if (!has_active_sessions())
    return 0;
  cfg = lookup_active_exec();
  if (!cfg)
    return 0;
  pt = bpf_get_current_pid_tgid();
  if (bpf_map_update_elem(&vfs_in_faccessat, &pt, &one, BPF_ANY) != 0)
    record_uncertain(cfg->exec_id);
  return 0;
}

SEC("fexit/do_faccessat")
int BPF_PROG(on_do_faccessat_exit, int dfd, const char *filename, int mode, int flags, long ret)
{
  __u64 pt;
  (void)dfd;
  (void)filename;
  (void)mode;
  (void)flags;
  (void)ret;
  pt = bpf_get_current_pid_tgid();
  bpf_map_delete_elem(&vfs_in_faccessat, &pt);
  return 0;
}

SEC("fexit/vfs_getxattr")
int BPF_PROG(
  on_vfs_getxattr,
  void *idmap,
  struct dentry *dentry,
  const char *name,
  void *value,
  __u64 size,
  __s64 ret
)
{
  (void)idmap;
  (void)name;
  (void)value;
  (void)size;
  if (!dentry || !has_active_sessions())
    return 0;
  if (ret >= 0 || ret == -61 || ret == -34)
    emit_dentry_meta_read(dentry, false);
  return 0;
}

SEC("fexit/vfs_listxattr")
int BPF_PROG(on_vfs_listxattr, struct dentry *dentry, char *list, __u64 size, __s64 ret)
{
  (void)list;
  (void)size;
  if (!dentry || !has_active_sessions())
    return 0;
  if (ret >= 0 || ret == -34)
    emit_dentry_meta_read(dentry, false);
  return 0;
}

/* Linux 6.8 dispatches POSIX ACL xattrs (system.posix_acl_*) directly to
 * vfs_get_acl(), bypassing vfs_getxattr(). */
SEC("fexit/vfs_get_acl")
int BPF_PROG(on_vfs_get_acl, void *idmap, struct dentry *dentry, const char *acl_name, void *ret)
{
  (void)idmap;
  (void)acl_name;
  if (!dentry || !has_active_sessions())
    return 0;
  if (ret == NULL || (unsigned long)ret < (unsigned long)-4095L ||
      (long)ret == -61L || (long)ret == -34L)
    emit_dentry_meta_read(dentry, false);
  return 0;
}

static __always_inline void emit_neg_lookup(
  const struct vfs_exec_cfg *cfg,
  int dfd,
  struct filename *fname,
  bool is_eexist
)
{
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  const char *kname;
  int nlen;
  struct vfs_rw_dual_path_event *ev;
  __u16 ev_flags = is_eexist ? VFS_FL_EEXIST : 0;

  if (!fname)
    return;

  scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
  if (!scratch) {
    record_uncertain(cfg->exec_id);
    return;
  }

  kname = BPF_CORE_READ(fname, name);
  if (!kname)
    return;

  nlen = bpf_probe_read_kernel_str(scratch->pending.path2, VFS_PATH_LEN, kname);
  if (nlen < 0 || nlen >= VFS_PATH_LEN) {
    record_uncertain(cfg->exec_id);
    return;
  }
  if (nlen <= 1)
    return;

  bool has_dd = rel_has_dotdot(scratch->pending.path2);

  if (scratch->pending.path2[0] == '/') {
    if (path_is_proc_prefix(scratch->pending.path2)) {
      if (path_has_proc_magic_seg(scratch->pending.path2)) {
        record_uncertain(cfg->exec_id);
        return;
      }
      if (!has_dd)
        return;
    }
    if (!has_dd && path_is_pseudo_fs_noise(scratch->pending.path2))
      return;
    scratch->pending.path[0] = '\0';
  } else {
    struct task_struct *task = (struct task_struct *)bpf_get_current_task_btf();
    struct dentry *base_dentry = NULL;
    struct inode *base_inode = NULL;
    __u32 base_s_dev = 0;

    if (dfd == CRAB_AT_FDCWD) {
      base_dentry = BPF_CORE_READ(task, fs, pwd.dentry);
    } else if (dfd >= 0) {
      struct files_struct *files = BPF_CORE_READ(task, files);
      struct fdtable *fdt = files ? BPF_CORE_READ(files, fdt) : NULL;
      if (fdt) {
        unsigned int max_fds = BPF_CORE_READ(fdt, max_fds);
        struct file **fd_arr = BPF_CORE_READ(fdt, fd);
        if (fd_arr && (unsigned int)dfd < max_fds) {
          struct file *df = NULL;
          if (bpf_probe_read_kernel(&df, sizeof(df), fd_arr + (unsigned int)dfd) == 0 && df)
            base_dentry = BPF_CORE_READ(df, f_path.dentry);
        }
      }
    }
    if (!base_dentry) {
      record_uncertain(cfg->exec_id);
      return;
    }
    base_inode = BPF_CORE_READ(base_dentry, d_inode);
    if (base_inode)
      base_s_dev = BPF_CORE_READ(base_inode, i_sb, s_dev);
    else
      base_s_dev = BPF_CORE_READ(base_dentry, d_sb, s_dev);

    if (!s_dev_matches(cfg, base_s_dev)) {
      unsigned long base_magic = base_inode
        ? BPF_CORE_READ(base_inode, i_sb, s_magic)
        : BPF_CORE_READ(base_dentry, d_sb, s_magic);
      if (base_magic == CRAB_PROC_SUPER_MAGIC &&
          (rel_has_proc_magic_seg(scratch->pending.path2) ||
           dentry_has_proc_magic_seg(base_dentry) ||
           has_dd)) {
        record_uncertain(cfg->exec_id);
        return;
      }
      if (rel_has_proc_magic_seg(scratch->pending.path2)) {
        record_uncertain(cfg->exec_id);
        return;
      }
      if (!has_dd)
        return;
    }

    if (!dentry_to_path(cfg, base_s_dev, base_dentry, scratch, scratch->pending.path, &ev_flags)) {
      record_uncertain(cfg->exec_id);
      return;
    }
    if (!has_dd && (ev_flags & VFS_FL_WORKSPACE_REL) == 0) {
      if (path_is_proc_prefix(scratch->pending.path)) {
        if (path_has_proc_magic_seg(scratch->pending.path)) {
          record_uncertain(cfg->exec_id);
          return;
        }
        return;
      }
      if (path_is_pseudo_fs_noise(scratch->pending.path))
        return;
    }
  }

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(cfg->exec_id);
    return;
  }
  ev->hdr.exec_id = cfg->exec_id;
  ev->hdr.ev_type = VFS_EV_NEG_LOOKUP;
  ev->hdr.ev_flags = ev_flags;
  ev->hdr.s_dev = 0;
  ev->hdr.nlink = 0;
  ev->hdr.ino = 0;
  ev->ino2 = 0;
  __builtin_memcpy(ev->path, scratch->pending.path, VFS_PATH_LEN);
  __builtin_memcpy(ev->path2, scratch->pending.path2, VFS_PATH_LEN);
  submit_vfs_event(cfg->exec_id, ev);
}

SEC("fexit/filename_lookup")
int BPF_PROG(
  on_filename_lookup,
  int dfd,
  struct filename *name,
  unsigned int flags,
  struct path *path,
  struct path *root,
  int ret
)
{
  (void)flags;
  if (!has_active_sessions())
    return 0;

  if (ret == -2 && name) {
    struct vfs_exec_cfg *cfg = lookup_active_exec();
    if (cfg) {
      if (root != NULL) {
        record_uncertain(cfg->exec_id);
      } else {
        emit_neg_lookup(cfg, dfd, name, false);
      }
    }
    return 0;
  }

  if (ret == 0 && path) {
    __u64 pt = bpf_get_current_pid_tgid();
    __u8 *in_acc = bpf_map_lookup_elem(&vfs_in_faccessat, &pt);
    if (in_acc != NULL && *in_acc != 0) {
      struct dentry *d = BPF_CORE_READ(path, dentry);
      if (d)
        emit_dentry_meta_read(d, false);
    }
  }
  return 0;
}

SEC("fexit/do_filp_open")
int BPF_PROG(
  on_do_filp_open,
  int dfd,
  struct filename *pathname,
  const struct open_flags *op,
  struct file *ret
)
{
  if (!has_active_sessions())
    return 0;

  if (((long)ret == -2L || (long)ret == -17L) && pathname) {
    struct vfs_exec_cfg *cfg = lookup_active_exec();
    if (cfg) {
      if (op && ((unsigned int)BPF_CORE_READ(op, lookup_flags) & CRAB_LOOKUP_IN_ROOT) != 0) {
        record_uncertain(cfg->exec_id);
      } else {
        emit_neg_lookup(cfg, dfd, pathname, (long)ret == -17L);
      }
    }
    return 0;
  }

  /* Positive O_PATH opens bypass security_file_open; record them as metadata
   * reads so existence/path probes via openat(O_PATH) enter read_keys. */
  if (ret != NULL && (unsigned long)ret < (unsigned long)-4095L && op) {
    unsigned int open_flag = (unsigned int)BPF_CORE_READ(op, open_flag);
    if ((open_flag & CRAB_O_PATH) != 0) {
      struct dentry *d = BPF_CORE_READ(ret, f_path.dentry);
      if (d)
        emit_dentry_meta_read(d, false);
    }
  }
  return 0;
}

/* Catch mkdir/symlink/link/mknod -EEXIST collisions, which Linux 6.8 returns
 * directly from filename_create() before entering vfs_mkdir/vfs_symlink/vfs_link. */
SEC("fexit/filename_create")
int BPF_PROG(
  on_filename_create,
  int dfd,
  struct filename *name,
  struct path *path,
  unsigned int lookup_flags,
  struct dentry *ret
)
{
  (void)path;
  if ((long)ret != -17L || !name || !has_active_sessions())
    return 0;
  {
    struct vfs_exec_cfg *cfg = lookup_active_exec();
    if (cfg) {
      if ((lookup_flags & CRAB_LOOKUP_IN_ROOT) != 0) {
        record_uncertain(cfg->exec_id);
      } else {
        emit_neg_lookup(cfg, dfd, name, true);
      }
    }
  }
  return 0;
}

static __always_inline void mark_file_inode_write(struct file *file, __u16 extra_flags, bool force_emit)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
  __u16 mode;
  __u64 ino;
  __u32 exec_id;

  if (!file)
    return;

  cfg = lookup_active_exec();
  if (!cfg)
    return;

  inode = BPF_CORE_READ(file, f_inode);
  if (!inode)
    return;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return;

  mode = BPF_CORE_READ(inode, i_mode);
  if (!CRAB_S_ISREG(mode))
    return;

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  exec_id = cfg->exec_id;
  if (dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP))
    return;
  if (!force_emit && dedup_is_set(exec_id, s_dev, ino, VFS_DEDUP_WRITE))
    return;
  if (emit_inode_event(
        exec_id,
        VFS_EV_INODE_WRITE,
        VFS_FL_WRITE | extra_flags,
        s_dev,
        ino,
        (__u32)BPF_CORE_READ(inode, __i_nlink)))
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_WRITE);
}

SEC("fexit/vfs_write")
int BPF_PROG(on_vfs_write, struct file *file, const char *buf, __u64 count, loff_t *pos, __s64 ret)
{
  (void)buf;
  (void)count;
  (void)pos;
  if (ret <= 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(file, 0, false);
  return 0;
}

SEC("fexit/vfs_writev")
int BPF_PROG(
  on_vfs_writev,
  struct file *file,
  const void *vec,
  unsigned long vlen,
  loff_t *pos,
  __u32 flags,
  __s64 ret
)
{
  (void)vec;
  (void)vlen;
  (void)pos;
  (void)flags;
  if (ret <= 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(file, 0, false);
  return 0;
}

SEC("fexit/vfs_fallocate")
int BPF_PROG(on_vfs_fallocate, struct file *file, int mode, loff_t offset, loff_t len, int ret)
{
  (void)mode;
  (void)offset;
  (void)len;
  if (ret != 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(file, 0, false);
  return 0;
}

SEC("fexit/vfs_copy_file_range")
int BPF_PROG(
  on_vfs_copy_file_range,
  struct file *file_in,
  loff_t pos_in,
  struct file *file_out,
  loff_t pos_out,
  __u64 len,
  unsigned int flags,
  __s64 ret
)
{
  (void)file_in;
  (void)pos_in;
  (void)pos_out;
  (void)len;
  (void)flags;
  if (ret <= 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(file_out, 0, false);
  return 0;
}

SEC("fexit/do_splice_direct")
int BPF_PROG(
  on_do_splice_direct,
  struct file *in,
  loff_t *ppos,
  struct file *out,
  loff_t *opos,
  __u64 len,
  unsigned int flags,
  __s64 ret
)
{
  (void)in;
  (void)ppos;
  (void)opos;
  (void)len;
  (void)flags;
  if (ret <= 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(out, 0, false);
  return 0;
}

SEC("fexit/do_splice")
int BPF_PROG(
  on_do_splice,
  struct file *in,
  loff_t *off_in,
  struct file *out,
  loff_t *off_out,
  __u64 len,
  unsigned int flags,
  __s64 ret
)
{
  (void)in;
  (void)off_in;
  (void)off_out;
  (void)len;
  (void)flags;
  if (ret <= 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(out, 0, false);
  return 0;
}

SEC("fexit/vfs_clone_file_range")
int BPF_PROG(
  on_vfs_clone_file_range,
  struct file *file_in,
  loff_t pos_in,
  struct file *file_out,
  loff_t pos_out,
  loff_t len,
  unsigned int remap_flags,
  loff_t ret
)
{
  (void)file_in;
  (void)pos_in;
  (void)pos_out;
  (void)len;
  (void)remap_flags;
  if (ret < 0 || !has_active_sessions())
    return 0;
  mark_file_inode_write(file_out, 0, false);
  return 0;
}

/* Conservative uncertainty downgrade when a tracked exec initializes io_uring
 * (async SQEs can perform file I/O outside synchronous syscall task context). */
SEC("fexit/io_uring_create")
int BPF_PROG(on_io_uring_create, unsigned int entries, void *p, void *params, int ret)
{
  struct vfs_exec_cfg *cfg;
  (void)entries;
  (void)p;
  (void)params;
  if (ret < 0 || !has_active_sessions())
    return 0;
  cfg = lookup_active_exec();
  if (cfg)
    record_uncertain(cfg->exec_id);
  return 0;
}

/* Conservative write attribution for MAP_SHARED | PROT_WRITE mappings: once
 * mapped writable+shared, userspace stores mutate page cache directly without
 * crossing VFS hooks, so the mapping itself marks the inode conservatively. */
SEC("fexit/security_mmap_file")
int BPF_PROG(on_security_mmap_file, struct file *file, unsigned long prot, unsigned long flags, int ret)
{
  if (ret != 0 || !file || !has_active_sessions())
    return 0;
  if ((prot & PROT_WRITE) == 0 || (flags & MAP_SHARED) == 0)
    return 0;
  mark_file_inode_write(file, 0, false);
  return 0;
}

/* Also catch shared read-only mappings later upgraded to PROT_WRITE via mprotect(). */
SEC("fexit/security_file_mprotect")
int BPF_PROG(
  on_security_file_mprotect,
  struct vm_area_struct *vma,
  unsigned long reqprot,
  unsigned long prot,
  int ret
)
{
  struct file *file;
  unsigned long vm_flags;

  (void)reqprot;
  if (ret != 0 || !vma || !has_active_sessions())
    return 0;
  if ((prot & PROT_WRITE) == 0)
    return 0;
  vm_flags = BPF_CORE_READ(vma, __vm_flags);
  if ((vm_flags & CRAB_VM_SHARED) == 0)
    return 0;
  file = BPF_CORE_READ(vma, vm_file);
  if (file)
    mark_file_inode_write(file, 0, false);
  return 0;
}

SEC("fexit/vfs_truncate")
int BPF_PROG(on_vfs_truncate, const struct path *path, loff_t length, int ret)
{
  struct vfs_exec_cfg *cfg;
  struct dentry *dentry;
  struct inode *inode;
  __u32 s_dev;
  __u64 ino;
  __u16 ev_flags;
  struct vfs_rw_path_event *ev;
  long dret;

  if (ret != 0 || !path)
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  dentry = BPF_CORE_READ(path, dentry);
  inode = BPF_CORE_READ(dentry, d_inode);
  if (!inode)
    return 0;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  ev_flags = VFS_FL_WRITE | VFS_FL_TRUNC;
  if (length == 0)
    ev_flags |= VFS_FL_TRUNC_ZERO;

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(cfg->exec_id);
    return 0;
  }
  ev->hdr.exec_id = cfg->exec_id;
  ev->hdr.ev_type = VFS_EV_PATH_WRITE;
  ev->hdr.ev_flags = ev_flags |
    (dentry_is_unhashed(BPF_CORE_READ(path, dentry)) ? VFS_FL_UNHASHED : 0);
  ev->hdr.s_dev = s_dev;
  ev->hdr.nlink = (__u32)BPF_CORE_READ(inode, __i_nlink);
  ev->hdr.ino = ino;
  ev->path[0] = '\0';
  dret = bpf_d_path((struct path *)path, ev->path, VFS_PATH_LEN);
  if (dret < 0) {
    bpf_ringbuf_discard(ev, 0);
    record_uncertain(cfg->exec_id);
    return 0;
  }
  if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 && path_is_tmp_prefix(ev->path)) {
    bpf_ringbuf_discard(ev, 0);
    return 0;
  }
  submit_vfs_event(cfg->exec_id, ev);
  dedup_mark(cfg->exec_id, s_dev, ino, VFS_DEDUP_WRITE);
  return 0;
}

/* Descriptor-based ftruncate(fd, length) enters do_truncate with filp != NULL. */
SEC("fexit/do_truncate")
int BPF_PROG(
  on_do_truncate,
  void *idmap,
  struct dentry *dentry,
  loff_t length,
  unsigned int time_attrs,
  struct file *filp,
  int ret
)
{
  __u16 extra;

  (void)idmap;
  (void)dentry;
  (void)time_attrs;
  if (ret != 0 || !filp || !has_active_sessions())
    return 0;
  extra = VFS_FL_TRUNC | (length == 0 ? VFS_FL_TRUNC_ZERO : 0);
  mark_file_inode_write(filp, extra, length == 0);
  return 0;
}

static __always_inline void emit_dentry_metadata_write(struct dentry *dentry, bool downgrade_on_dir)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
  __u16 mode;
  __u64 ino;
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  struct vfs_rw_path_event *ev;
  __u16 ev_flags = VFS_FL_WRITE;

  if (!dentry || !has_active_sessions())
    return;

  cfg = lookup_active_exec();
  if (!cfg)
    return;

  inode = BPF_CORE_READ(dentry, d_inode);
  if (!inode)
    return;

  s_dev = BPF_CORE_READ(inode, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return;

  mode = BPF_CORE_READ(inode, i_mode);
  if (CRAB_S_ISDIR(mode)) {
    /* Explicit directory metadata updates (chmod/chown/utimensat/touch/xattr/ACL)
     * affect directory stat/traversal checks across the subtree and conservatively
     * downgrade rw_sets_exact without adding synthetic directory write keys. */
    if (!downgrade_on_dir)
      return;
    scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
    if (!scratch) {
      record_uncertain(cfg->exec_id);
      return;
    }
    if (!dentry_to_path(cfg, s_dev, dentry, scratch, scratch->pending.path, &ev_flags)) {
      record_uncertain(cfg->exec_id);
      return;
    }
    if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
        (ev_flags & VFS_FL_WORKSPACE_REL) == 0 &&
        path_is_tmp_prefix(scratch->pending.path)) {
      return;
    }
    record_uncertain(cfg->exec_id);
    return;
  }

  /* Unhashed dentry (e.g. open(a) -> unlink(a) -> fchmod/fchown/futimens(fd)):
   * emit VFS_EV_INODE_WRITE rather than VFS_EV_PATH_WRITE so the deleted name
   * is never rebound; surviving unseen hardlinks (nlink > 0, paths < nlink)
   * then properly downgrade rw_sets_exact while orphaned nlink==0 stays exact. */
  if (BPF_CORE_READ(dentry, d_hash.pprev) == NULL) {
    ino = (__u64)BPF_CORE_READ(inode, i_ino);
    if (!dedup_is_set(cfg->exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP)) {
      emit_inode_event(
        cfg->exec_id,
        VFS_EV_INODE_WRITE,
        VFS_FL_WRITE,
        s_dev,
        ino,
        (__u32)BPF_CORE_READ(inode, __i_nlink)
      );
    }
    return;
  }

  scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
  if (!scratch) {
    record_uncertain(cfg->exec_id);
    return;
  }

  ino = (__u64)BPF_CORE_READ(inode, i_ino);
  if (!dentry_to_path(cfg, s_dev, dentry, scratch, scratch->pending.path, &ev_flags)) {
    record_uncertain(cfg->exec_id);
    return;
  }
  if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
      (ev_flags & VFS_FL_WORKSPACE_REL) == 0 &&
      path_is_tmp_prefix(scratch->pending.path)) {
    return;
  }

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(cfg->exec_id);
    return;
  }
  ev->hdr.exec_id = cfg->exec_id;
  ev->hdr.ev_type = VFS_EV_PATH_WRITE;
  ev->hdr.ev_flags = ev_flags;
  ev->hdr.s_dev = s_dev;
  ev->hdr.nlink = (__u32)BPF_CORE_READ(inode, __i_nlink);
  ev->hdr.ino = ino;
  __builtin_memcpy(ev->path, scratch->pending.path, VFS_PATH_LEN);
  submit_vfs_event(cfg->exec_id, ev);
}

/* Unified metadata-mutation hook covering chmod, chown, and utimensat/futimens
 * (touch). Pure ATTR_SIZE calls are skipped here because vfs_truncate and
 * do_truncate already capture them with VFS_FL_TRUNC_ZERO precision. */
SEC("fexit/notify_change")
int BPF_PROG(
  on_notify_change,
  void *idmap,
  struct dentry *dentry,
  struct iattr *attr,
  void *delegated_inode,
  int ret
)
{
  unsigned int ia_valid;
  bool dir_sensitive;
  (void)idmap;
  (void)delegated_inode;
  if (ret != 0 || !dentry || !attr || !has_active_sessions())
    return 0;
  ia_valid = BPF_CORE_READ(attr, ia_valid);
  if ((ia_valid & CRAB_ATTR_SIZE) != 0)
    return 0;
  if ((ia_valid & (CRAB_ATTR_MODE | CRAB_ATTR_UID | CRAB_ATTR_GID |
                   CRAB_ATTR_MTIME | CRAB_ATTR_CTIME)) == 0)
    return 0;
  /* Any explicit notify_change on a directory (chmod, chown, or utimensat)
   * conservatively downgrades rw_sets_exact so directory stat conflicts are
   * never missed while keeping net_write_keys aligned with zfs diff parity. */
  dir_sensitive = true;
  emit_dentry_metadata_write(dentry, dir_sensitive);
  return 0;
}

SEC("fexit/vfs_setxattr")
int BPF_PROG(
  on_vfs_setxattr,
  void *idmap,
  struct dentry *dentry,
  const char *name,
  const void *value,
  __u64 size,
  int flags,
  int ret
)
{
  (void)idmap;
  (void)name;
  (void)value;
  (void)size;
  (void)flags;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_metadata_write(dentry, true);
  return 0;
}

SEC("fexit/vfs_removexattr")
int BPF_PROG(on_vfs_removexattr, void *idmap, struct dentry *dentry, const char *name, int ret)
{
  (void)idmap;
  (void)name;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_metadata_write(dentry, true);
  return 0;
}

/* Linux 6.8 dispatches POSIX ACL mutations directly to vfs_set_acl / vfs_remove_acl. */
SEC("fexit/vfs_set_acl")
int BPF_PROG(
  on_vfs_set_acl,
  void *idmap,
  struct dentry *dentry,
  const char *acl_name,
  void *kacl,
  int ret
)
{
  (void)idmap;
  (void)acl_name;
  (void)kacl;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_metadata_write(dentry, true);
  return 0;
}

SEC("fexit/vfs_remove_acl")
int BPF_PROG(on_vfs_remove_acl, void *idmap, struct dentry *dentry, const char *acl_name, int ret)
{
  (void)idmap;
  (void)acl_name;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_metadata_write(dentry, true);
  return 0;
}

static __always_inline void stash_single_ns_op(
  __u16 ev_type,
  __u16 ev_flags,
  struct inode *dir,
  struct dentry *dentry
)
{
  struct vfs_exec_cfg *cfg;
  __u32 s_dev;
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  struct inode *target_inode;
  __u64 pid_tgid;
  __u16 flags = ev_flags;

  if (!dir || !dentry)
    return;

  cfg = lookup_active_exec();
  if (!cfg)
    return;

  s_dev = BPF_CORE_READ(dir, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return;

  scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
  if (!scratch) {
    record_uncertain(cfg->exec_id);
    return;
  }

  target_inode = BPF_CORE_READ(dentry, d_inode);
  scratch->pending.exec_id = cfg->exec_id;
  scratch->pending.ev_type = ev_type;
  scratch->pending.s_dev = s_dev;
  scratch->pending.nlink = target_inode ? (__u32)BPF_CORE_READ(target_inode, __i_nlink) : 0;
  scratch->pending.ino = target_inode ? (__u64)BPF_CORE_READ(target_inode, i_ino) : 0;
  scratch->pending.ino2 = 0;
  scratch->pending.path2[0] = '\0';
  if (!dentry_to_path(cfg, s_dev, dentry, scratch, scratch->pending.path, &flags)) {
    record_uncertain(cfg->exec_id);
    return;
  }
  /* Never skip symlink creations/unlinks or multiply-linked unlinks under /tmp
   * so userspace always observes /tmp symlink TOCTOU and surviving hardlink
   * alias nlink/ctime mutations. */
  {
    __u16 target_mode = target_inode != NULL ? BPF_CORE_READ(target_inode, i_mode) : 0;
    bool is_symlink_op = (ev_type == VFS_EV_SYMLINK) ||
                         (target_inode != NULL && CRAB_S_ISLNK(target_mode));
    bool is_multi_unlink = (ev_type == VFS_EV_UNLINK && target_inode != NULL &&
                            !CRAB_S_ISDIR(target_mode) && scratch->pending.nlink > 1);
    if (is_symlink_op)
      flags |= VFS_FL_IS_SYMLINK;
    scratch->pending.ev_flags = flags;
    if (!is_symlink_op && !is_multi_unlink &&
        (cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
        (flags & VFS_FL_WORKSPACE_REL) == 0 &&
        path_is_tmp_prefix(scratch->pending.path))
      return;
  }

  pid_tgid = bpf_get_current_pid_tgid();
  if (bpf_map_update_elem(&vfs_pending_ns, &pid_tgid, &scratch->pending, BPF_ANY) != 0)
    record_uncertain(cfg->exec_id);
}

static __always_inline void finish_single_ns_op(int ret, __u16 expected_type, struct dentry *dentry)
{
  __u64 pid_tgid = bpf_get_current_pid_tgid();
  struct vfs_pending_ns_op *pending;
  struct vfs_rw_path_event *ev;
  __u64 ino;

  pending = bpf_map_lookup_elem(&vfs_pending_ns, &pid_tgid);
  if (!pending)
    return;

  if (pending->ev_type != expected_type) {
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return;
  }

  if (ret != 0) {
    /* Failed mkdir/symlink returning -EEXIST (-17) observed that the target path
     * already exists; record it as a metadata read. */
    if (ret == -17 && (expected_type == VFS_EV_MKDIR || expected_type == VFS_EV_SYMLINK)) {
      ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
      if (!ev) {
        record_drop(pending->exec_id);
      } else {
        ev->hdr.exec_id = pending->exec_id;
        ev->hdr.ev_type = VFS_EV_META_READ;
        ev->hdr.ev_flags = VFS_FL_READ | (pending->ev_flags & VFS_FL_WORKSPACE_REL);
        ev->hdr.s_dev = pending->s_dev;
        ev->hdr.nlink = 0;
        ev->hdr.ino = pending->ino;
        __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
        submit_vfs_event(pending->exec_id, ev);
      }
    }
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return;
  }

  ino = pending->ino;
  if (ino == 0 && dentry) {
    struct inode *di = BPF_CORE_READ(dentry, d_inode);
    if (di)
      ino = (__u64)BPF_CORE_READ(di, i_ino);
  }

  if ((expected_type == VFS_EV_UNLINK || expected_type == VFS_EV_RMDIR) && ino != 0) {
    dedup_clear_inode(pending->exec_id, pending->s_dev, ino);
  }

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(pending->exec_id);
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return;
  }
  ev->hdr.exec_id = pending->exec_id;
  ev->hdr.ev_type = pending->ev_type;
  ev->hdr.ev_flags = pending->ev_flags;
  ev->hdr.s_dev = pending->s_dev;
  ev->hdr.nlink = pending->nlink;
  ev->hdr.ino = ino;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  submit_vfs_event(pending->exec_id, ev);
  bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
}

SEC("fentry/vfs_unlink")
int BPF_PROG(on_vfs_unlink_enter, void *idmap, struct inode *dir, struct dentry *dentry, void *delegated)
{
  (void)idmap;
  (void)delegated;
  if (!has_active_sessions())
    return 0;
  stash_single_ns_op(VFS_EV_UNLINK, VFS_FL_WRITE, dir, dentry);
  return 0;
}

SEC("fexit/vfs_unlink")
int BPF_PROG(on_vfs_unlink_exit, void *idmap, struct inode *dir, struct dentry *dentry, void *delegated, int ret)
{
  (void)idmap;
  (void)dir;
  (void)delegated;
  if (!has_active_sessions())
    return 0;
  finish_single_ns_op(ret, VFS_EV_UNLINK, dentry);
  return 0;
}

SEC("fentry/vfs_rmdir")
int BPF_PROG(on_vfs_rmdir_enter, void *idmap, struct inode *dir, struct dentry *dentry)
{
  (void)idmap;
  if (!has_active_sessions())
    return 0;
  stash_single_ns_op(VFS_EV_RMDIR, VFS_FL_WRITE, dir, dentry);
  return 0;
}

SEC("fexit/vfs_rmdir")
int BPF_PROG(on_vfs_rmdir_exit, void *idmap, struct inode *dir, struct dentry *dentry, int ret)
{
  (void)idmap;
  (void)dir;
  if (!has_active_sessions())
    return 0;
  finish_single_ns_op(ret, VFS_EV_RMDIR, dentry);
  return 0;
}

SEC("fentry/vfs_mkdir")
int BPF_PROG(on_vfs_mkdir_enter, void *idmap, struct inode *dir, struct dentry *dentry, umode_t mode)
{
  (void)idmap;
  (void)mode;
  if (!has_active_sessions())
    return 0;
  stash_single_ns_op(VFS_EV_MKDIR, VFS_FL_CREATED | VFS_FL_WRITE, dir, dentry);
  return 0;
}

SEC("fexit/vfs_mkdir")
int BPF_PROG(on_vfs_mkdir_exit, void *idmap, struct inode *dir, struct dentry *dentry, umode_t mode, int ret)
{
  (void)idmap;
  (void)dir;
  (void)mode;
  if (!has_active_sessions())
    return 0;
  finish_single_ns_op(ret, VFS_EV_MKDIR, dentry);
  return 0;
}

SEC("fentry/vfs_symlink")
int BPF_PROG(on_vfs_symlink_enter, void *idmap, struct inode *dir, struct dentry *dentry, const char *oldname)
{
  (void)idmap;
  (void)oldname;
  if (!has_active_sessions())
    return 0;
  stash_single_ns_op(VFS_EV_SYMLINK, VFS_FL_CREATED | VFS_FL_WRITE, dir, dentry);
  return 0;
}

SEC("fexit/vfs_symlink")
int BPF_PROG(on_vfs_symlink_exit, void *idmap, struct inode *dir, struct dentry *dentry, const char *oldname, int ret)
{
  (void)idmap;
  (void)dir;
  (void)oldname;
  if (!has_active_sessions())
    return 0;
  finish_single_ns_op(ret, VFS_EV_SYMLINK, dentry);
  return 0;
}

SEC("fentry/vfs_rename")
int BPF_PROG(on_vfs_rename_enter, struct renamedata *rd)
{
  struct vfs_exec_cfg *cfg;
  struct inode *old_dir;
  struct dentry *old_dentry;
  struct dentry *new_dentry;
  struct inode *old_inode;
  struct inode *new_inode;
  unsigned int rd_flags;
  __u32 s_dev;
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  __u64 pid_tgid;
  __u16 ev_flags;

  if (!rd || !has_active_sessions())
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  old_dir = BPF_CORE_READ(rd, old_dir);
  old_dentry = BPF_CORE_READ(rd, old_dentry);
  new_dentry = BPF_CORE_READ(rd, new_dentry);
  if (!old_dir || !old_dentry || !new_dentry)
    return 0;

  s_dev = BPF_CORE_READ(old_dir, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
  if (!scratch) {
    record_uncertain(cfg->exec_id);
    return 0;
  }

  old_inode = BPF_CORE_READ(old_dentry, d_inode);
  new_inode = BPF_CORE_READ(new_dentry, d_inode);
  rd_flags = BPF_CORE_READ(rd, flags);

  ev_flags = VFS_FL_WRITE | (new_inode != NULL ? VFS_FL_DST_EXISTED : 0);
  if ((rd_flags & CRAB_RENAME_EXCHANGE) != 0)
    ev_flags |= VFS_FL_RENAME_EXCHANGE;
  bool involves_symlink = false;
  bool old_is_dir = false;
  bool new_is_dir = false;
  if (old_inode) {
    __u16 old_mode = BPF_CORE_READ(old_inode, i_mode);
    if (CRAB_S_ISDIR(old_mode)) {
      ev_flags |= VFS_FL_IS_DIR;
      old_is_dir = true;
    }
    if (CRAB_S_ISLNK(old_mode))
      involves_symlink = true;
  }
  if (new_inode) {
    __u16 new_mode = BPF_CORE_READ(new_inode, i_mode);
    if (CRAB_S_ISDIR(new_mode)) {
      ev_flags |= VFS_FL_IS_DIR;
      new_is_dir = true;
    }
    if (CRAB_S_ISLNK(new_mode))
      involves_symlink = true;
  }

  scratch->pending.exec_id = cfg->exec_id;
  scratch->pending.ev_type = VFS_EV_RENAME;
  scratch->pending.s_dev = s_dev;
  /* Directories cannot be hardlinked and always have __i_nlink >= 2. */
  scratch->pending.nlink = (new_inode && !new_is_dir) ? (__u32)BPF_CORE_READ(new_inode, __i_nlink) : 0;
  scratch->pending.ino = old_inode ? (__u64)BPF_CORE_READ(old_inode, i_ino) : 0;
  scratch->pending.ino2 = new_inode ? (__u64)BPF_CORE_READ(new_inode, i_ino) : 0;
  if (!dentry_to_path(cfg, s_dev, old_dentry, scratch, scratch->pending.path, &ev_flags) ||
      !dentry_to_path(cfg, s_dev, new_dentry, scratch, scratch->pending.path2, &ev_flags)) {
    record_uncertain(cfg->exec_id);
    return 0;
  }
  if (involves_symlink)
    ev_flags |= VFS_FL_IS_SYMLINK;
  {
    __u32 old_nlink = (old_inode && !old_is_dir) ? (__u32)BPF_CORE_READ(old_inode, __i_nlink) : 0;
    bool involves_hardlink = (scratch->pending.nlink > 1) || (old_nlink > 1);
    if (!involves_symlink && !involves_hardlink &&
        (cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
        (ev_flags & VFS_FL_WORKSPACE_REL) == 0 &&
        path_is_tmp_prefix(scratch->pending.path) &&
        path_is_tmp_prefix(scratch->pending.path2)) {
      return 0;
    }
  }
  scratch->pending.ev_flags = ev_flags;

  pid_tgid = bpf_get_current_pid_tgid();
  if (bpf_map_update_elem(&vfs_pending_ns, &pid_tgid, &scratch->pending, BPF_ANY) != 0)
    record_uncertain(cfg->exec_id);
  return 0;
}

SEC("fexit/vfs_rename")
int BPF_PROG(on_vfs_rename_exit, struct renamedata *rd, int ret)
{
  __u64 pid_tgid;
  struct vfs_pending_ns_op *pending;
  struct vfs_rw_dual_path_event *ev;

  (void)rd;
  if (!has_active_sessions())
    return 0;

  pid_tgid = bpf_get_current_pid_tgid();
  pending = bpf_map_lookup_elem(&vfs_pending_ns, &pid_tgid);
  if (!pending)
    return 0;

  if (pending->ev_type != VFS_EV_RENAME || ret != 0) {
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return 0;
  }

  if ((pending->ev_flags & VFS_FL_RENAME_EXCHANGE) == 0 && pending->ino2 != 0) {
    dedup_clear_inode(pending->exec_id, pending->s_dev, pending->ino2);
  }
  if (pending->ino != 0) {
    /* Clear TMP_SKIP/write dedup in case a file was moved out of /tmp into workspace. */
    struct vfs_dedup_key tmp_key = {
      .exec_id = pending->exec_id,
      .s_dev = pending->s_dev,
      .ino = pending->ino,
      .mask = VFS_DEDUP_TMP_SKIP,
      .pad = 0,
    };
    bpf_map_delete_elem(&vfs_inode_dedup, &tmp_key);
    tmp_key.mask = VFS_DEDUP_WRITE;
    bpf_map_delete_elem(&vfs_inode_dedup, &tmp_key);
  }

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(pending->exec_id);
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return 0;
  }
  ev->hdr.exec_id = pending->exec_id;
  ev->hdr.ev_type = VFS_EV_RENAME;
  ev->hdr.ev_flags = pending->ev_flags;
  ev->hdr.s_dev = pending->s_dev;
  ev->hdr.nlink = pending->nlink;
  ev->hdr.ino = pending->ino;
  ev->ino2 = pending->ino2;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  __builtin_memcpy(ev->path2, pending->path2, VFS_PATH_LEN);
  submit_vfs_event(pending->exec_id, ev);
  bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
  return 0;
}

SEC("fentry/vfs_link")
int BPF_PROG(
  on_vfs_link_enter,
  struct dentry *old_dentry,
  void *idmap,
  struct inode *dir,
  struct dentry *new_dentry,
  void *delegated
)
{
  struct vfs_exec_cfg *cfg;
  struct inode *old_inode;
  __u32 s_dev;
  __u32 zero = 0;
  struct vfs_scratch *scratch;
  __u64 pid_tgid;
  __u16 ev_flags = VFS_FL_CREATED | VFS_FL_WRITE;

  (void)idmap;
  (void)delegated;
  if (!old_dentry || !dir || !new_dentry || !has_active_sessions())
    return 0;

  cfg = lookup_active_exec();
  if (!cfg)
    return 0;

  s_dev = BPF_CORE_READ(dir, i_sb, s_dev);
  if (!s_dev_matches(cfg, s_dev))
    return 0;

  scratch = bpf_map_lookup_elem(&vfs_scratch_heap, &zero);
  if (!scratch) {
    record_uncertain(cfg->exec_id);
    return 0;
  }

  old_inode = BPF_CORE_READ(old_dentry, d_inode);
  scratch->pending.exec_id = cfg->exec_id;
  scratch->pending.ev_type = VFS_EV_LINK;
  scratch->pending.s_dev = s_dev;
  scratch->pending.nlink = old_inode ? (__u32)BPF_CORE_READ(old_inode, __i_nlink) : 0;
  scratch->pending.ino = old_inode ? (__u64)BPF_CORE_READ(old_inode, i_ino) : 0;
  scratch->pending.ino2 = 0;
  if (!dentry_to_path(cfg, s_dev, old_dentry, scratch, scratch->pending.path, &ev_flags) ||
      !dentry_to_path(cfg, s_dev, new_dentry, scratch, scratch->pending.path2, &ev_flags)) {
    record_uncertain(cfg->exec_id);
    return 0;
  }
  if (scratch->pending.nlink <= 1 &&
      (cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
      (ev_flags & VFS_FL_WORKSPACE_REL) == 0 &&
      path_is_tmp_prefix(scratch->pending.path) &&
      path_is_tmp_prefix(scratch->pending.path2)) {
    return 0;
  }
  scratch->pending.ev_flags = ev_flags;

  pid_tgid = bpf_get_current_pid_tgid();
  if (bpf_map_update_elem(&vfs_pending_ns, &pid_tgid, &scratch->pending, BPF_ANY) != 0)
    record_uncertain(cfg->exec_id);
  return 0;
}

SEC("fexit/vfs_link")
int BPF_PROG(
  on_vfs_link_exit,
  struct dentry *old_dentry,
  void *idmap,
  struct inode *dir,
  struct dentry *new_dentry,
  void *delegated,
  int ret
)
{
  __u64 pid_tgid;
  struct vfs_pending_ns_op *pending;
  struct vfs_rw_dual_path_event *ev;

  (void)old_dentry;
  (void)idmap;
  (void)dir;
  (void)new_dentry;
  (void)delegated;
  if (!has_active_sessions())
    return 0;

  pid_tgid = bpf_get_current_pid_tgid();
  pending = bpf_map_lookup_elem(&vfs_pending_ns, &pid_tgid);
  if (!pending)
    return 0;

  if (pending->ev_type != VFS_EV_LINK || ret != 0) {
    if (pending->ev_type == VFS_EV_LINK && ret == -17) {
      struct vfs_rw_path_event *mev = bpf_ringbuf_reserve(&vfs_events, sizeof(*mev), 0);
      if (!mev) {
        record_drop(pending->exec_id);
      } else {
        mev->hdr.exec_id = pending->exec_id;
        mev->hdr.ev_type = VFS_EV_META_READ;
        mev->hdr.ev_flags = VFS_FL_READ | (pending->ev_flags & VFS_FL_WORKSPACE_REL);
        mev->hdr.s_dev = pending->s_dev;
        mev->hdr.nlink = 0;
        mev->hdr.ino = 0;
        __builtin_memcpy(mev->path, pending->path2, VFS_PATH_LEN);
        submit_vfs_event(pending->exec_id, mev);
      }
    }
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return 0;
  }

  if (pending->ino != 0) {
    struct vfs_dedup_key tmp_key = {
      .exec_id = pending->exec_id,
      .s_dev = pending->s_dev,
      .ino = pending->ino,
      .mask = VFS_DEDUP_TMP_SKIP,
      .pad = 0,
    };
    bpf_map_delete_elem(&vfs_inode_dedup, &tmp_key);
    tmp_key.mask = VFS_DEDUP_WRITE;
    bpf_map_delete_elem(&vfs_inode_dedup, &tmp_key);
  }

  ev = bpf_ringbuf_reserve(&vfs_events, sizeof(*ev), 0);
  if (!ev) {
    record_drop(pending->exec_id);
    bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
    return 0;
  }
  ev->hdr.exec_id = pending->exec_id;
  ev->hdr.ev_type = VFS_EV_LINK;
  ev->hdr.ev_flags = pending->ev_flags;
  ev->hdr.s_dev = pending->s_dev;
  ev->hdr.nlink = pending->nlink;
  ev->hdr.ino = pending->ino;
  ev->ino2 = 0;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  __builtin_memcpy(ev->path2, pending->path2, VFS_PATH_LEN);
  submit_vfs_event(pending->exec_id, ev);
  bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
  return 0;
}
