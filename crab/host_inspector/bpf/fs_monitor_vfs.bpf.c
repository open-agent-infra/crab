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
  __u32 pad;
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

static __always_inline bool emit_inode_event(
  __u32 exec_id,
  __u16 ev_type,
  __u16 ev_flags,
  __u32 s_dev,
  __u64 ino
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
  ev->pad = 0;
  ev->ino = ino;
  bpf_ringbuf_submit(ev, 0);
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
    ev->hdr.ev_flags = 0;
    ev->hdr.s_dev = s_dev;
    ev->hdr.pad = 0;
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
    bpf_ringbuf_submit(ev, 0);
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_DIR_OPEN);
    return 0;
  }

  if (!CRAB_S_ISREG(mode) && !CRAB_S_ISLNK(mode))
    return 0;

  {
    __u32 f_mode = BPF_CORE_READ(file, f_mode);
    __u32 f_flags = BPF_CORE_READ(file, f_flags);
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

    if (!created && !trunc) {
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
    ev->hdr.ev_flags = ev_flags;
    ev->hdr.s_dev = s_dev;
    ev->hdr.pad = 0;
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
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_TMP_SKIP);
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_PATH_KNOWN);
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_WRITE);
      return 0;
    }
    if (!writable_fd && !created && !trunc &&
        (cfg->cfg_flags & VFS_CFG_SKIP_RO_SYS) != 0 &&
        path_is_ro_sys_noise(ev->path)) {
      bpf_ringbuf_discard(ev, 0);
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
      return 0;
    }
    /* Submit OPEN record BEFORE marking dedup so concurrent writers cannot
     * skip path binding or arrive before OPEN commits. */
    bpf_ringbuf_submit(ev, 0);
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_PATH_KNOWN);
    if (created || trunc)
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_WRITE);
    if (ev_flags & VFS_FL_READ)
      dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_READ);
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
  if (emit_inode_event(exec_id, VFS_EV_DIR_SCAN, 0, s_dev, ino))
    dedup_mark(exec_id, s_dev, ino, VFS_DEDUP_DIR_SCAN);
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
  if (emit_inode_event(exec_id, VFS_EV_INODE_WRITE, VFS_FL_WRITE | extra_flags, s_dev, ino))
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
  ev->hdr.ev_flags = ev_flags;
  ev->hdr.s_dev = s_dev;
  ev->hdr.pad = 0;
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
  bpf_ringbuf_submit(ev, 0);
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

static __always_inline void emit_dentry_metadata_write(struct dentry *dentry)
{
  struct vfs_exec_cfg *cfg;
  struct inode *inode;
  __u32 s_dev;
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
  ev->hdr.pad = 0;
  ev->hdr.ino = ino;
  __builtin_memcpy(ev->path, scratch->pending.path, VFS_PATH_LEN);
  bpf_ringbuf_submit(ev, 0);
}

SEC("fexit/chmod_common")
int BPF_PROG(on_chmod_common, const struct path *path, umode_t mode, int ret)
{
  struct dentry *dentry;
  (void)mode;
  if (ret != 0 || !path || !has_active_sessions())
    return 0;
  dentry = BPF_CORE_READ(path, dentry);
  emit_dentry_metadata_write(dentry);
  return 0;
}

SEC("fexit/chown_common")
int BPF_PROG(on_chown_common, const struct path *path, __u32 user, __u32 group, int ret)
{
  struct dentry *dentry;
  (void)user;
  (void)group;
  if (ret != 0 || !path || !has_active_sessions())
    return 0;
  dentry = BPF_CORE_READ(path, dentry);
  emit_dentry_metadata_write(dentry);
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
  emit_dentry_metadata_write(dentry);
  return 0;
}

SEC("fexit/vfs_removexattr")
int BPF_PROG(on_vfs_removexattr, void *idmap, struct dentry *dentry, const char *name, int ret)
{
  (void)idmap;
  (void)name;
  if (ret != 0 || !dentry || !has_active_sessions())
    return 0;
  emit_dentry_metadata_write(dentry);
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
  scratch->pending.pad = 0;
  scratch->pending.ino = target_inode ? (__u64)BPF_CORE_READ(target_inode, i_ino) : 0;
  scratch->pending.ino2 = 0;
  scratch->pending.path2[0] = '\0';
  if (!dentry_to_path(cfg, s_dev, dentry, scratch, scratch->pending.path, &flags)) {
    record_uncertain(cfg->exec_id);
    return;
  }
  scratch->pending.ev_flags = flags;
  if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
      (flags & VFS_FL_WORKSPACE_REL) == 0 &&
      path_is_tmp_prefix(scratch->pending.path))
    return;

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
  ev->hdr.pad = 0;
  ev->hdr.ino = ino;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  bpf_ringbuf_submit(ev, 0);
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
  if (old_inode) {
    __u16 old_mode = BPF_CORE_READ(old_inode, i_mode);
    if (CRAB_S_ISDIR(old_mode))
      ev_flags |= VFS_FL_IS_DIR;
  }
  if (new_inode) {
    __u16 new_mode = BPF_CORE_READ(new_inode, i_mode);
    if (CRAB_S_ISDIR(new_mode))
      ev_flags |= VFS_FL_IS_DIR;
  }

  scratch->pending.exec_id = cfg->exec_id;
  scratch->pending.ev_type = VFS_EV_RENAME;
  scratch->pending.s_dev = s_dev;
  scratch->pending.pad = 0;
  scratch->pending.ino = old_inode ? (__u64)BPF_CORE_READ(old_inode, i_ino) : 0;
  scratch->pending.ino2 = new_inode ? (__u64)BPF_CORE_READ(new_inode, i_ino) : 0;
  if (!dentry_to_path(cfg, s_dev, old_dentry, scratch, scratch->pending.path, &ev_flags) ||
      !dentry_to_path(cfg, s_dev, new_dentry, scratch, scratch->pending.path2, &ev_flags)) {
    record_uncertain(cfg->exec_id);
    return 0;
  }
  if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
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
  ev->hdr.pad = 0;
  ev->hdr.ino = pending->ino;
  ev->ino2 = pending->ino2;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  __builtin_memcpy(ev->path2, pending->path2, VFS_PATH_LEN);
  bpf_ringbuf_submit(ev, 0);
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
  scratch->pending.pad = 0;
  scratch->pending.ino = old_inode ? (__u64)BPF_CORE_READ(old_inode, i_ino) : 0;
  scratch->pending.ino2 = 0;
  if (!dentry_to_path(cfg, s_dev, old_dentry, scratch, scratch->pending.path, &ev_flags) ||
      !dentry_to_path(cfg, s_dev, new_dentry, scratch, scratch->pending.path2, &ev_flags)) {
    record_uncertain(cfg->exec_id);
    return 0;
  }
  if ((cfg->cfg_flags & VFS_CFG_SKIP_TMP) != 0 &&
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
  ev->hdr.pad = 0;
  ev->hdr.ino = pending->ino;
  ev->ino2 = 0;
  __builtin_memcpy(ev->path, pending->path, VFS_PATH_LEN);
  __builtin_memcpy(ev->path2, pending->path2, VFS_PATH_LEN);
  bpf_ringbuf_submit(ev, 0);
  bpf_map_delete_elem(&vfs_pending_ns, &pid_tgid);
  return 0;
}
