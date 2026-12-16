#ifndef CRAB_VFS_RW_SHARED_H
#define CRAB_VFS_RW_SHARED_H

#include <linux/types.h>

#define VFS_PATH_LEN 512

enum vfs_rw_event_type {
  VFS_EV_FILE_OPEN = 1,
  VFS_EV_DIR_OPEN = 2,
  VFS_EV_DIR_SCAN = 3,
  VFS_EV_INODE_WRITE = 4,
  VFS_EV_PATH_WRITE = 5,
  VFS_EV_UNLINK = 6,
  VFS_EV_RMDIR = 7,
  VFS_EV_MKDIR = 8,
  VFS_EV_RENAME = 9,
  VFS_EV_SYMLINK = 10,
  VFS_EV_LINK = 11,
  VFS_EV_META_READ = 12,
  VFS_EV_NEG_LOOKUP = 13,
};

enum vfs_rw_event_flags {
  VFS_FL_READ = 1U << 0,
  VFS_FL_WRITE = 1U << 1,
  VFS_FL_CREATED = 1U << 2,
  VFS_FL_TRUNC = 1U << 3,
  VFS_FL_DST_EXISTED = 1U << 4,
  VFS_FL_WRITABLE_FD = 1U << 5,
  VFS_FL_TRUNC_ZERO = 1U << 6,
  VFS_FL_RENAME_EXCHANGE = 1U << 7,
  VFS_FL_IS_DIR = 1U << 8,
  VFS_FL_WORKSPACE_REL = 1U << 9,
  VFS_FL_EEXIST = 1U << 10,
  VFS_FL_IS_SYMLINK = 1U << 11,
  VFS_FL_UNHASHED = 1U << 12,
};

enum vfs_dedup_mask {
  VFS_DEDUP_PATH_KNOWN = 1U,
  VFS_DEDUP_READ = 2U,
  VFS_DEDUP_WRITE = 3U,
  VFS_DEDUP_DIR_OPEN = 4U,
  VFS_DEDUP_DIR_SCAN = 5U,
  VFS_DEDUP_TMP_SKIP = 6U,
};

#define VFS_CFG_SKIP_TMP    (1U << 0)
#define VFS_CFG_SKIP_RO_SYS (1U << 1)

struct vfs_exec_cfg {
  __u32 exec_id;
  __u32 rootfs_s_dev;
  __u32 workspace_s_dev;
  __u32 cfg_flags;
  __u64 workspace_root_ino;
};

struct vfs_dedup_key {
  __u32 exec_id;
  __u32 s_dev;
  __u64 ino;
  __u32 mask;
  __u32 pad;
};

struct vfs_rw_hdr {
  __u32 exec_id;
  __u16 ev_type;
  __u16 ev_flags;
  __u32 s_dev;
  __u32 nlink;
  __u64 ino;
};

struct vfs_rw_path_event {
  struct vfs_rw_hdr hdr;
  char path[VFS_PATH_LEN];
};

struct vfs_rw_dual_path_event {
  struct vfs_rw_hdr hdr;
  __u64 ino2;
  char path[VFS_PATH_LEN];
  char path2[VFS_PATH_LEN];
};

#endif /* CRAB_VFS_RW_SHARED_H */
